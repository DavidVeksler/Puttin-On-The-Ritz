"""Shared parts of the hero human builder: the shaped body at double density with the sculpt's detail, its rig,
posing with inverse kinematics and corrective smoothing, ambient occlusion and thickness per vertex.

Everything is metres, z up, facing -y, the left side at +x. Meshes are built at rest (the sculpt's standing pose), posed, and the pose becomes the new
rest pose: what ships is the corrected surface itself, and the runtime skeleton only adds small movement to it.
"""
import json
import math
import os
import subprocess
import tempfile

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
WORK = os.path.join(ROOT, 'cache', 'humans')

# Blender orders a new mesh's edges by its thread count (it stops mattering at 8), and subdividing numbers the new points in edge order. Outfits and covered
# skin are lists by point number, so with fewer threads the clothes come out torn.
if bpy.context.scene.render.threads < 8:
    raise SystemExit('human builds need at least 8 Blender threads: run with -t 8 or more')


def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for block in (bpy.data.meshes, bpy.data.armatures):
        for b in list(block):
            if not b.users:
                block.remove(b)


def update():
    bpy.context.view_layer.update()


def activate(obj, *others):
    bpy.ops.object.select_all(action='DESELECT')
    for o in (obj, *others):
        o.select_set(True)
    bpy.context.view_layer.objects.active = obj


def link(obj):
    bpy.context.collection.objects.link(obj)
    return obj


def coords(mesh):
    out = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get('co', out)
    return out.reshape(-1, 3)


def set_coords(mesh, co):
    mesh.vertices.foreach_set('co', np.asarray(co, float).ravel())
    mesh.update()


def vertex_normals(mesh):
    out = np.empty(len(mesh.vertices) * 3)
    mesh.vertex_normals.foreach_get('vector', out)
    return out.reshape(-1, 3)


def edge_array(mesh):
    out = np.empty(len(mesh.edges) * 2, int)
    mesh.edges.foreach_get('vertices', out)
    return out.reshape(-1, 2)


def smooth_field(field, edges, count, steps, amount=0.5):
    """Laplacian smoothing of a per-vertex field."""
    degree = np.bincount(edges.ravel(), minlength=count).astype(float)
    degree = np.maximum(degree, 1).reshape(-1, *([1] * (field.ndim - 1)))
    for _ in range(steps):
        total = np.zeros_like(field)
        np.add.at(total, edges[:, 0], field[edges[:, 1]])
        np.add.at(total, edges[:, 1], field[edges[:, 0]])
        field = field * (1 - amount) + total / degree * amount
    return field


def bvh_of(co, faces):
    return BVHTree.FromPolygons([Vector(p) for p in co], [tuple(int(i) for i in p) for p in faces])


def polygons(mesh):
    return [tuple(p.vertices) for p in mesh.polygons]


def ramp(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- the body

def mesh_from(name, co, source, keep, weights=None, joints=None):
    start = np.r_[0, np.cumsum(source['size'])]
    loops, uvs = source['loops'], source['uv']
    ids = np.flatnonzero(keep)
    faces = [loops[start[i]:start[i + 1]] for i in ids]
    uv = np.concatenate([uvs[start[i]:start[i + 1]] for i in ids])
    used = np.unique(np.concatenate(faces))
    remap = np.full(len(co), -1)
    remap[used] = np.arange(len(used))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(co[used].tolist(), [], [remap[f].tolist() for f in faces])
    mesh.uv_layers.new(name='UVMap').data.foreach_set('uv', uv.ravel())
    obj = link(bpy.data.objects.new(name, mesh))
    mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
    if weights is not None:
        for j, joint in enumerate(joints):
            group = obj.vertex_groups.new(name=str(joint))
            w = weights[used, j]
            for i in np.flatnonzero(w > 0.002):
                group.add([int(i)], float(w[i]), 'REPLACE')
    return obj


def subdivide(obj):
    modifier = obj.modifiers.new('Subdivide', 'SUBSURF')
    modifier.levels = modifier.render_levels = 1
    modifier.boundary_smooth = 'PRESERVE_CORNERS'
    activate(obj)
    bpy.ops.object.modifier_apply(modifier=modifier.name)


class Human:
    """One character at rest: `body` (skin), `rig`, eye centres and the blink displacement."""

    def __init__(self, cid, spec):
        self.id, self.spec = cid, spec
        base = spec['base']
        own = {k: v for k, v in np.load(os.path.join(WORK, f'{cid}.npz')).items()}
        shaped = {k: v for k, v in np.load(os.path.join(WORK, f'{cid}-shaped.npz')).items()}
        neutral = np.load(os.path.join(WORK, f'wrapped-{base}.npz'))
        sculpt = np.load(os.path.join(WORK, f'sculpt-{base}.npz'))
        self.scale = float(shaped['scale'])
        self.height = spec['height']
        joints = [str(j) for j in own['joint_names']]
        keep = shaped['kind'] != 2
        body = mesh_from('skin', shaped['co'], own, keep, own['weights'], joints)
        opened = mesh_from('open', shaped['co'], own, keep)
        closed = mesh_from('closed', shaped['co'] + shaped['closed'], own, keep)
        wrapped = mesh_from('wrapped', neutral['co'], own, keep)
        for o in (body, opened, closed, wrapped):
            subdivide(o)
        # A quad becomes four; the subdivision keeps the order of the faces.
        self.head_faces = np.repeat(shaped['kind'][keep] == 1, own['size'][keep])
        self.add_detail(body, wrapped, sculpt, spec['sculpt'])
        self.closed = coords(closed.data) - coords(opened.data)
        self.ears = np.zeros(len(self.closed), bool)               # known for a picture face; otherwise the builders look for them round the usual place
        for o in (opened, closed, wrapped):
            bpy.data.objects.remove(o, do_unlink=True)
        self.looks = {}                                            # expressions: name to displacement (wear_face)
        if 'face_points' in shaped:
            self.wear_face(body, shaped, own, keep)
        self.body = body
        self.eyes = {s: Vector(shaped['eye_' + s]) for s in 'LR'}
        self.eye_radius = float(shaped.get('eye_radius', 0.0121 * self.scale))
        # A picture face brings the brows of its picture: rows as in human_face.BROW, at the sculpt's scale, for the left and the right side.
        self.brow_arcs = {side: rows[:, :3] / self.scale for side, rows in zip('LR', shaped['brows'])} if 'brows' in shaped else None
        self.rig = make_rig(joints, shaped['joint_head'], shaped['joint_tail'], own['joint_parent'])
        # Where the ears are, as a point on the left side: a picture face has its own, up to 15 mm from the average, and hairline, haircut and skin go round them.
        ears = coords(body.data)[self.ears] if self.ears.any() else None
        self.ear_middle = None if ears is None else np.array([np.abs(ears[:, 0] - self.eyes['L'].x / 2 - self.eyes['R'].x / 2).mean(), *ears[:, 1:].mean(0)])
        if 'face_points' in shaped:
            self.close_lips()
        self.fit_lids()
        if 'face_points' in shaped:
            self.settle_blink()
            self.settle_looks()
        else:
            self.borrow_looks(body, own, keep)
        bind(body, self.rig)

    def close_lips(self, over=0.00015, rings=3):
        """Bring the inner edges of the lips together. The inside of the mouth is left out of the mesh, so any gap shows what is behind the head as a bright line."""
        if not self.find_lips():
            return
        co = coords(self.body.data)
        move = self.lips_together(co, over, rings)
        set_coords(self.body.data, co + move)
        print(f'{self.id}: lips closed, the gap was {np.abs(move[self.lips[0], 2]).max() * 2000:.1f} mm at most')

    def find_lips(self):
        """The open line between the lips: its points, the upper edge and the lower from corner to corner."""
        self.lips = None
        mesh = self.body.data
        co, middle, faces = coords(mesh), (self.eyes['L'] + self.eyes['R']) / 2, {}
        for p in mesh.polygons:
            for key in p.edge_keys:
                faces[key] = faces.get(key, 0) + 1
        rim = np.unique([k for k, n in faces.items() if n == 1])
        d = (co[rim] - np.array(middle)) / self.scale
        rim = rim[(d[:, 2] < -0.045) & (d[:, 2] > -0.095) & (np.abs(d[:, 0]) < 0.035) & (d[:, 1] < 0.0)]
        if len(rim) < 12:
            print(f'{self.id}: no open line between the lips')
            return False
        x, z = co[rim, 0], co[rim, 2]
        left, right = rim[np.argmin(x)], rim[np.argmax(x)]
        # the edge runs from corner to corner twice: walk it to tell the upper lip from the lower
        near = {int(i): [] for i in rim}
        for (a, b), n in faces.items():
            if n == 1 and a in near and b in near:
                near[a].append(b)
                near[b].append(a)
        lines = []
        for first in near[int(left)]:
            walk, last = [int(left), first], int(left)
            while walk[-1] != right and len(walk) <= len(rim):
                walk.append(next(i for i in near[walk[-1]] if i != last))
                last = walk[-2]
            lines.append(np.array(walk))
        lines.sort(key=lambda w: -co[w, 2].mean())
        self.lips = rim, lines[0], lines[1]
        return True

    def lips_together(self, co, over=0.00015, rings=3):
        """What moves the inner edges of the lips of a face at `co` onto each other."""
        rim, *lines = self.lips
        move = np.zeros_like(co)
        for line, other, way in ((lines[0], lines[1], -1), (lines[1], lines[0], 1)):
            inner, order = line[1:-1], np.argsort(co[other, 0])
            meet = np.stack([np.interp(co[inner, 0], co[other[order], 0], co[other[order], k]) for k in (1, 2)], -1)
            move[inner, 1:] = (meet - co[inner, 1:]) / 2 + [0, way * over]
        fixed, edges = np.zeros(len(co), bool), edge_array(self.body.data)
        fixed[rim] = True
        for ring in range(rings):                                   # the lips follow their edges, less with every row of points
            grow = np.zeros(len(co), bool)
            grow[edges[fixed[edges[:, 1]], 0]] = grow[edges[fixed[edges[:, 0]], 1]] = True
            grow &= ~fixed
            total, count = np.zeros_like(co), np.zeros(len(co))
            for a, b in ((0, 1), (1, 0)):
                use = grow[edges[:, a]] & fixed[edges[:, b]]
                np.add.at(total, edges[use, a], move[edges[use, b]])
                np.add.at(count, edges[use, a], 1)
            move[grow] = (total / np.maximum(count, 1)[:, None])[grow] * (1 - (ring + 1) / (rings + 1))
            fixed |= grow
        return move

    def settle_looks(self):
        """The expressions leave the lids to the blink (round an eye they fade out), and the lips stay shut in them: there is no mouth behind."""
        co = coords(self.body.data)
        near = np.min([np.linalg.norm(co - np.array(self.eyes[side]), axis=1) for side in 'LR'], axis=0) / self.eye_radius
        for name, move in self.looks.items():
            move = move * ramp(near, 1.12, 1.9)[:, None]
            if name == 'smile' and getattr(self, 'lips', None) is not None:
                move = move + self.lips_together(co + move)
            self.looks[name] = move
            print(f'{self.id}: {name} moves up to {np.linalg.norm(move, axis=1).max() * 1000:.1f} mm')

    def settle_blink(self, over=0.0006, shut=1.15):
        """Scale a picture face's blink, eye by eye, so that the lids meet with `over` to spare at the runtime's full blink (SHUT in src/humans/hero.ts): the shapes are made
        for wide open eyes and carry the upper lid down over the cheek of a face whose eyes are half closed."""
        from human_face import rim_lines, resample
        for side, lines in rim_lines(self).items():
            up, low = (resample(lines[k], 41)[8:33] for k in ('upper', 'lower'))
            share = np.max((up[:, 2] - low[:, 2] + over * self.scale) / np.maximum(low[:, 5] - up[:, 5], 1e-4))
            one = (coords(self.body.data)[:, 0] - (self.eyes['L'].x + self.eyes['R'].x) / 2) * (1 if side == 'L' else -1) > 0
            self.closed[one] *= share / shut
            print(f'{self.id}: blink {side} shuts at {share:.2f} of its shape')
        self.fit_lids(shut)

    def places(self, body, own, keep, pairs, fine):
        """Which point of a face file (double density, `fine` points) each point of the body is, by its place in the mesh."""
        mesh = body.data
        start = np.r_[0, np.cumsum(own['size'])]
        ids = np.flatnonzero(keep)
        used = np.unique(np.concatenate([own['loops'][start[i]:start[i + 1]] for i in ids]))
        n, whole, total = len(used), len(own['co']), len(mesh.vertices)
        at = np.full(total, -1)
        at[:n] = used
        at[total - len(ids):] = fine - len(own['size']) + ids
        ends = [[] for _ in range(total)]
        for e in mesh.edges:
            a, b = sorted(e.vertices)
            if a < n:
                ends[b].append(int(used[a]))
        place = {tuple(sorted(p)): whole + k for k, p in enumerate(pairs.tolist())}
        for i in range(n, total - len(ids)):
            at[i] = place[tuple(sorted(ends[i]))]
        return at, used, ends, ids, start

    def borrow_looks(self, body, own, keep):
        """A sculpted face has no fit of its own: it moves as the picture faces do on average (tools/face_looks.py), to the measure of its eyes."""
        folder = os.path.join(ROOT, 'assets', 'human-faces')
        looks, pairs = np.load(os.path.join(folder, 'looks.npz')), np.load(os.path.join(folder, 'hiwot', 'face.npz'))['pairs']
        at = self.places(body, own, keep, pairs, len(looks['smile']))[0]
        size = (self.eyes['L'] - self.eyes['R']).length / float(looks['span'])
        head = coords(body.data)[:, 2] > self.eyes['L'].z - 0.16 * self.scale
        self.looks = {k: looks[k][at] * 1e-6 * size * head[:, None] for k in ('smile', 'brow')}
        self.find_lips()
        self.settle_looks()

    def wear_face(self, body, shaped, own, keep):
        """The head of a picture face (wrap.py `put_face`) at double density, blended into the neck, and its own blink. Points are matched by their place in the mesh:
        a point of the body, the middle of an edge (known by its two ends) or the middle of a face."""
        mesh, total = body.data, len(body.data.vertices)
        at, used, ends, ids, start = self.places(body, own, keep, shaped['face_pairs'], len(shaped['face_points']))
        n = len(used)
        w = shaped['face_weight']
        weight = np.empty(total)
        weight[:n] = w[used]
        weight[n:total - len(ids)] = [w[ends[i]].mean() for i in range(n, total - len(ids))]
        weight[total - len(ids):] = [w[own['loops'][start[i]:start[i + 1]]].mean() for i in ids]
        co, move = coords(mesh), weight[:, None]
        set_coords(mesh, np.where(move > 0, co + move * (shaped['face_points'][at] - co), co))
        self.closed = self.closed * (1 - move) + shaped['face_blink'][at] * move
        self.looks = {k[5:]: shaped[k][at] * move for k in shaped if k.startswith('look_')}
        self.ears = shaped['face_ears'][at]
        print(f'{self.id}: picture face on {int((weight == 1).sum())} points, {int(((weight > 0) & (weight < 1)).sum())} in the join')

    def add_detail(self, body, wrapped, sculpt, amount):
        """Project the subdivided wrap onto the sculpt and add the difference: clavicles, tendons, lid creases, nail edges."""
        target = bvh_of(sculpt['co'], sculpt['tri'])
        mesh = wrapped.data
        co, edges = coords(mesh), edge_array(mesh)
        start = co.copy()
        for smoothing in (3, 1, 1):
            normal = vertex_normals(mesh)
            move = np.zeros_like(co)
            for i in range(len(co)):
                q, n, _f, _d = target.find_nearest(Vector(co[i]), 0.012)
                if q is not None and n.dot(Vector(normal[i])) > 0.5:
                    move[i] = q - Vector(co[i])
            co = co + smooth_field(move, edges, len(co), smoothing)
            set_coords(mesh, co)
        detail = (co - start) * amount * self.scale
        size = np.linalg.norm(detail, axis=1) * 1000
        print(f'{self.id}: sculpt detail mean {size.mean():.2f} mm, max {size.max():.1f} mm, {len(co)} vertices')
        set_coords(body.data, coords(body.data) + detail)

    def fit_lids(self, reach=1.0):
        """Keep skin off the eyeballs: no vertex of the face lies inside a sphere slightly larger than the eye, open or shut."""
        co = coords(self.body.data)
        for side in 'LR':
            c, r = np.array(self.eyes[side]), self.eye_radius
            d = np.linalg.norm(co - c, axis=1)
            near = (d < r + 0.0003) & (co[:, 1] < c[1] + r * 0.9)
            co[near] = c + (co[near] - c) / d[near, None] * (r + 0.0003)
            shut = co + self.closed * reach
            d = np.linalg.norm(shut - c, axis=1)
            near = (d < r + 0.0004) & (np.linalg.norm(self.closed, axis=1) > 1e-5)
            shut[near] = c + (shut[near] - c) / d[near, None] * (r + 0.0004)
            self.closed = (shut - co) / reach
        set_coords(self.body.data, co)


# ---------------------------------------------------------------- rig and pose

def make_rig(names, head, tail, parent):
    rig = link(bpy.data.objects.new('rig', bpy.data.armatures.new('rig')))
    activate(rig)
    bpy.ops.object.mode_set(mode='EDIT')
    bones = []
    for i, name in enumerate(names):
        b = rig.data.edit_bones.new(name)
        b.head, b.tail = Vector(head[i]), Vector(tail[i])
        if (b.tail - b.head).length < 0.004:
            b.tail = b.head + Vector((0, 0, 0.02))
        bones.append(b)
    for b, p in zip(bones, parent):
        if p >= 0:
            b.parent = bones[p]
    bpy.ops.object.mode_set(mode='OBJECT')
    return rig


def bind(obj, rig):
    for m in list(obj.modifiers):
        obj.modifiers.remove(m)
    m = obj.modifiers.new('Armature', 'ARMATURE')
    m.object = rig
    m.use_deform_preserve_volume = True


class Poser:
    """Poses bones in world space; every call leaves the children where the rotation puts them."""

    def __init__(self, rig):
        self.rig = rig
        self.rest = {b.name: rig.matrix_world @ b.matrix_local for b in rig.data.bones}

    def head(self, bone):
        update()
        return self.rig.matrix_world @ self.rig.pose.bones[bone].head

    def turn(self, bone, axis, degrees, about=None):
        update()
        pb = self.rig.pose.bones[bone]
        pivot = Vector(about) if about else pb.head.copy()
        pb.matrix = Matrix.Translation(pivot) @ Matrix.Rotation(math.radians(degrees), 4, Vector(axis)) @ Matrix.Translation(-pivot) @ pb.matrix
        update()

    def aim(self, bone, child, direction):
        now = self.head(child) - self.head(bone)
        q = now.normalized().rotation_difference(Vector(direction).normalized())
        if q.angle > 1e-5:
            self.turn(bone, q.axis, math.degrees(q.angle))

    def shift(self, bone, offset):
        update()
        pb = self.rig.pose.bones[bone]
        pb.matrix = Matrix.Translation(Vector(offset)) @ pb.matrix
        update()

    def limb(self, upper, lower, end, target, pole):
        """Two-bone reach: `end`'s head goes to `target`, the middle joint bends towards the direction `pole`."""
        a, b, c = self.head(upper), self.head(lower), self.head(end)
        l1, l2 = (b - a).length, (c - b).length
        line = Vector(target) - a
        d = min(line.length, (l1 + l2) * 0.9995)
        along = line.normalized()
        bend = Vector(pole) - along * Vector(pole).dot(along)
        bend.normalize()
        x = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
        y = math.sqrt(max(0.0, l1 * l1 - x * x))
        self.aim(upper, lower, along * x + bend * y)
        self.aim(lower, end, a + along * d - self.head(lower))

    def plant(self, bone, yaw=0, pitch=0, roll=0):
        """Give `bone` its rest orientation in the world, turned about z by `yaw`, x by `pitch`, y by `roll`: a flat foot stays flat."""
        update()
        pb = self.rig.pose.bones[bone]
        r = Matrix.Rotation(math.radians(yaw), 4, 'Z') @ Matrix.Rotation(math.radians(pitch), 4, 'X') @ Matrix.Rotation(math.radians(roll), 4, 'Y')
        pb.matrix = Matrix.Translation(pb.head) @ r @ self.rest[bone].to_3x3().to_4x4()
        update()

    def fingers(self, side, curl, thumb=(0, 0), each=None):
        """Curl the fingers towards the palm, degrees per joint, deeper from the index to the little finger. `each` overrides a finger's factor."""
        sx = 1 if side == 'Left' else -1
        for finger, grade in (('Index', 0.75), ('Middle', 0.95), ('Ring', 1.1), ('Pinky', 1.2)):
            grade = (each or {}).get(finger, grade)
            for j, part in ((1, 0.75), (2, 1.0), (3, 0.6)):
                across = (self.head(side + 'HandPinky1') - self.head(side + 'HandIndex1')).normalized()
                self.turn(f'{side}Hand{finger}{j}', across, sx * curl * grade * part)
        across = (self.head(side + 'HandPinky1') - self.head(side + 'HandIndex1')).normalized()
        if thumb[0]:
            along = (self.head(side + 'HandMiddle1') - self.head(side + 'Hand')).normalized()
            self.turn(f'{side}HandThumb1', along, sx * thumb[0])
        if thumb[1]:
            for j in (2, 3):
                self.turn(f'{side}HandThumb{j}', across, sx * thumb[1])


class Mirrored:
    """A Poser seen in a mirror: the same calls pose the other side."""

    def __init__(self, poser):
        self.p = poser

    @staticmethod
    def bone(name):
        return name.replace('Left', '#').replace('Right', 'Left').replace('#', 'Right')

    @staticmethod
    def flip(v):
        return Vector((-v[0], v[1], v[2]))

    def head(self, bone):
        return self.flip(self.p.head(self.bone(bone)))

    def turn(self, bone, axis, degrees, about=None):
        self.p.turn(self.bone(bone), (axis[0], -axis[1], -axis[2]), degrees, self.flip(about) if about else None)

    def aim(self, bone, child, direction):
        self.p.aim(self.bone(bone), self.bone(child), self.flip(direction))

    def shift(self, bone, offset):
        self.p.shift(self.bone(bone), self.flip(offset))

    def limb(self, upper, lower, end, target, pole):
        self.p.limb(self.bone(upper), self.bone(lower), self.bone(end), self.flip(target), self.flip(pole))

    def plant(self, bone, yaw=0, pitch=0, roll=0):
        self.p.plant(self.bone(bone), -yaw, pitch, -roll)

    def fingers(self, side, curl, thumb=(0, 0), each=None):
        self.p.fingers(self.bone(side), curl, thumb, each)


JOINTS = (('Arm', 1.5), ('ForeArm', 0.9), ('Hand', 0.7), ('UpLeg', 1.7), ('Leg', 1.1), ('Foot', 0.8))


def correct(obj, rig, iterations=12):
    """Delta-mush around the big joints: linear skinning's creases and lost volume are relaxed against the rest shape."""
    co = coords(obj.data)
    w = np.zeros(len(co))
    for name, r in JOINTS:
        for s in ('Left', 'Right'):
            p = np.array(rig.data.bones[s + name].head_local)
            w = np.maximum(w, np.exp(-(((co - p) / (r * 0.075)) ** 2).sum(1)))
    group = obj.vertex_groups.get('Joints') or obj.vertex_groups.new(name='Joints')
    for i in np.flatnonzero(w > 0.02):
        group.add([int(i)], float(min(1, w[i] * 1.3)), 'REPLACE')
    m = obj.modifiers.new('Correct', 'CORRECTIVE_SMOOTH')
    m.factor, m.iterations, m.smooth_type, m.rest_source = 0.6, iterations, 'LENGTH_WEIGHTED', 'ORCO'
    m.vertex_group = 'Joints'
    return m


def evaluated_coords(obj):
    update()
    e = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = e.to_mesh()
    co = coords(mesh).copy()
    e.to_mesh_clear()
    matrix = np.array(obj.matrix_world)
    return co @ matrix[:3, :3].T + matrix[:3, 3]


def freeze_pose(rig, meshes):
    """Every mesh takes its posed shape and the pose becomes the armature's rest pose."""
    shapes = [evaluated_coords(o) for o in meshes]
    for o, co in zip(meshes, shapes):
        for m in list(o.modifiers):
            o.modifiers.remove(m)
        set_coords(o.data, co)
    activate(rig)
    bpy.ops.object.mode_set(mode='POSE')
    bpy.ops.pose.armature_apply(selected=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    for o in meshes:
        bind(o, rig)


def copy_weights(target, source, limit=4, even=0.0):
    """Skin weights from the nearest points of the source surface (both in the same pose). `even` (metres): from all that lies about as near, falling off over that distance. A joint that turns
    far makes a ripple of every small step in the weights: an edge or a cord on a raised arm comes out ragged."""
    mesh = source.data
    tree = KDTree(len(mesh.vertices))
    for i, v in enumerate(mesh.vertices):
        tree.insert(v.co, i)
    tree.balance()
    names = {g.index: g.name for g in source.vertex_groups if g.name != 'Joints'}
    groups = {n: target.vertex_groups.get(n) or target.vertex_groups.new(name=n) for n in names.values()}
    for v in target.data.vertices:
        total = {}
        found = tree.find_n(v.co, 48 if even else 4)
        for _co, i, d in found:
            k = math.exp(-(d * d - found[0][2] ** 2) / (2 * even * even)) if even else 1 / (d + 0.002)
            for g in mesh.vertices[i].groups:
                if g.group in names:
                    total[names[g.group]] = total.get(names[g.group], 0) + g.weight * k
        top = sorted(total.items(), key=lambda t: -t[1])[:limit]
        s = sum(w for _n, w in top)
        for n, w in top:
            groups[n].add([v.index], w / s, 'REPLACE')


def torso_and_legs(obj):
    """The faces no arm or hand moves: what a garment collides with. Returns the polygon list over all vertices."""
    arms = {g.index for g in obj.vertex_groups if any(k in g.name for k in ('Arm', 'Hand'))}
    limb = np.array([sum(g.weight for g in v.groups if g.group in arms) > 0.4 for v in obj.data.vertices])
    return [tuple(p.vertices) for p in obj.data.polygons if not limb[list(p.vertices)].any()]


# ---------------------------------------------------------------- lying on something

class Seat:
    """The sling of a sunbed, the same curve as `lineAt` and `sling` in src/city-render/beach-furniture-parts.ts; its z runs towards the feet, ours (y) towards the head."""

    def __init__(self, spec):
        self.z, self.h = np.array(spec['line'], float).T
        self.half, self.sag = spec['half'], spec['sag']

    def height(self, x, y):
        zz = np.clip(-np.asarray(y, float), self.z[0], self.z[-1])
        i = np.clip(np.searchsorted(self.z, zz), 1, len(self.z) - 1)
        a, b = np.maximum(0, np.arange(len(self.z)) - 1), np.minimum(len(self.z) - 1, np.arange(len(self.z)) + 1)
        slope = (self.h[b] - self.h[a]) / (self.z[b] - self.z[a])
        d = self.z[i] - self.z[i - 1]
        t = (zz - self.z[i - 1]) / d
        m0, m1 = slope[i - 1] * d, slope[i] * d
        line = (2 * t ** 3 - 3 * t ** 2 + 1) * self.h[i - 1] + (t ** 3 - 2 * t ** 2 + t) * m0 + (-2 * t ** 3 + 3 * t ** 2) * self.h[i] + (t ** 3 - t ** 2) * m1
        return line - self.sag * (1 - np.clip(np.abs(x) / self.half, 0, 1) ** 2)

    def plane(self, y):
        k = float(self.height(0, y + 0.02) - self.height(0, y - 0.02)) / 0.04
        return Vector((0, y, float(self.height(0, y)))), Vector((0, -k, 1)).normalized()

    def press(self, co, normal, edges):
        """Flesh that would sink into the sling is flattened on it, and what it displaces swells out round the contact."""
        sunk = np.maximum(0, self.height(co[:, 0], co[:, 1]) + 0.0012 - co[:, 2])
        spread = smooth_field(sunk, edges, len(co), 40, 0.6)
        free = sunk <= 0
        out = co + normal * (np.minimum(spread * 0.9, 0.006) * free)[:, None]
        floor = self.height(out[:, 0], out[:, 1]) + 0.0012
        out[:, 2] = np.maximum(out[:, 2], floor)
        print(f'  contact: {100 * (sunk > 0).mean():.1f}% of the skin, up to {sunk.max() * 1000:.0f} mm pressed in')
        return out


# ---------------------------------------------------------------- light that is baked

def sphere_directions(count):
    i = np.arange(count) + 0.5
    phi, theta = np.arccos(1 - 2 * i / count), math.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]


def occlusion(objects, blockers, reach=0.6, rays=48):
    """Cosine-weighted open sky per vertex of each object, against all blockers (also the figure itself), and the mean open direction: a list of (sky, direction).
    The rays are cast by tools/open-sky.mjs."""
    tris = []
    for o in blockers:
        o.data.calc_loop_triangles()
        at = np.empty(len(o.data.loop_triangles) * 3, int)
        o.data.loop_triangles.foreach_get('vertices', at)
        tris.append(coords(o.data)[at].ravel())
    ends = np.cumsum([0] + [len(o.data.vertices) for o in objects])
    with tempfile.TemporaryDirectory() as folder:
        for name, values in (('tris', np.concatenate(tris)), ('points', np.concatenate([coords(o.data) for o in objects])), ('normals', np.concatenate([vertex_normals(o.data) for o in objects])),
                             ('directions', sphere_directions(rays * 2))):
            np.asarray(values, np.float32).tofile(os.path.join(folder, name))
        with open(os.path.join(folder, 'args.json'), 'w') as f:
            json.dump({'reach': reach, 'lift': 0.0015}, f)
        subprocess.run(['node', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools', 'open-sky.mjs'), folder], check=True)
        sky = np.fromfile(os.path.join(folder, 'sky'), np.float32).reshape(-1, 4).astype(float)
    return [(sky[a:b, 0], sky[a:b, 1:]) for a, b in zip(ends, ends[1:])]


def open_uv(obj, way, name='Open'):
    """Store a direction per vertex as a further UV pair (octahedral, in glTF's axes; the exporter turns v over)."""
    d = np.c_[way[:, 0], way[:, 2], -way[:, 1]]
    d = d / np.maximum(np.abs(d).sum(1, keepdims=True), 1e-9)
    e = d[:, :2].copy()
    back = d[:, 2] < 0
    sign = np.where(d[:, :2] >= 0, 1, -1)
    e[back] = ((1 - np.abs(d[:, 1::-1])) * sign)[back]
    e = np.clip(e * 0.5 + 0.5, 0, 1)
    e[:, 1] = 1 - e[:, 1]
    mesh = obj.data
    first = mesh.uv_layers.active.name
    layer = mesh.uv_layers.get(name) or mesh.uv_layers.new(name=name, do_init=False)
    loops = np.empty(len(mesh.loops), int)
    mesh.loops.foreach_get('vertex_index', loops)
    layer.data.foreach_set('uv', e[loops].ravel())
    mesh.uv_layers.active = mesh.uv_layers[first]


def thickness(obj, limit=0.03):
    """How far light travels through the figure behind each vertex, 0 thin to 1 at `limit` metres."""
    tree = bvh_of(coords(obj.data), polygons(obj.data))
    co, normal = coords(obj.data), vertex_normals(obj.data)
    out = np.ones(len(co))
    for i in range(len(co)):
        hit = tree.ray_cast(Vector(co[i] - normal[i] * 0.0008), Vector(-normal[i]), limit)
        if hit[0] is not None:
            out[i] = hit[3] / limit
    return out


def curvature(obj):
    """Mean curvature in 1/m per vertex, positive where the surface is convex."""
    mesh = obj.data
    co, n, e = coords(mesh), vertex_normals(mesh), edge_array(mesh)
    d = co[e[:, 1]] - co[e[:, 0]]
    k = ((n[e[:, 1]] - n[e[:, 0]]) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9)
    total, count = np.zeros(len(co)), np.zeros(len(co))
    for c in (0, 1):
        np.add.at(total, e[:, c], k)
        np.add.at(count, e[:, c], 1)
    return smooth_field(total / np.maximum(count, 1), e, len(co), 2)


# ---------------------------------------------------------------- previews

PREVIEW = {'shorts': (0.55, 0.09, 0.02), 'cord': (0.8, 0.78, 0.7), 'top': (0.02, 0.1, 0.12), 'sarong': (0.8, 0.78, 0.7), 'briefs': (0.02, 0.1, 0.12), 'hair': (0.02, 0.015, 0.01)}


def preview(path, views, res=(700, 1000), samples=24, colour=(0.45, 0.3, 0.22)):
    """Cycles stills on the CPU under one soft sun and a sky, for judging shape and pose. views: (name, camera, look at, lens)."""
    scene = bpy.context.scene
    scene.render.engine, scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = 'CYCLES', 'CPU', samples, True
    if 'preview-sun' not in bpy.data.objects:
        world = scene.world or bpy.data.worlds.new('preview')
        scene.world = world
        world.use_nodes = True
        world.node_tree.nodes['Background'].inputs[0].default_value = (0.5, 0.55, 0.6, 1)
        sun = link(bpy.data.objects.new('preview-sun', bpy.data.lights.new('preview-sun', 'SUN')))
        sun.data.energy, sun.data.angle = 3.0, 0.12
        sun.rotation_euler = (math.radians(38), 0, math.radians(-30))
        link(bpy.data.objects.new('preview-cam', bpy.data.cameras.new('preview-cam')))
    for o in bpy.data.objects:
        if o.type == 'MESH' and not o.data.materials:
            m = bpy.data.materials.new(o.name)
            m.use_nodes = True
            c = colour if o.name.startswith('skin') else PREVIEW.get(o.name.split('.')[0], (0.5, 0.5, 0.5))
            b = m.node_tree.nodes['Principled BSDF']
            b.inputs['Base Color'].default_value = (*c, 1)
            b.inputs['Roughness'].default_value = 0.5
            b.inputs['Specular IOR Level'].default_value = 0.3
            o.data.materials.append(m)
    cam = bpy.data.objects['preview-cam']
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = res
    os.makedirs(path, exist_ok=True)
    for name, at, to, lens in views:
        cam.location = at
        cam.rotation_euler = (Vector(to) - Vector(at)).to_track_quat('-Z', 'Y').to_euler()
        cam.data.lens, cam.data.clip_start = lens, 0.02
        scene.render.filepath = os.path.join(os.path.abspath(path), name + '.png')
        bpy.ops.render.render(write_still=True)

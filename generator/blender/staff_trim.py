"""The station staff's marks, drawn by us on a finished outfit, never by the picture model: two bronze lines at each cuff, 2 mm wide
and 2 mm apart, and the fan in a circle (assets/emblem.json) on the wearer's left chest. An outfit asks for them with `"trim": "staff"` in wardrobe.json.

`"trim": "sole"` gives shoes a pale sole in the same spare dye: their lowest SOLE metres are cut off along a level plane and dyed apart, so an outfit with no
inner layer may ask for it (`colors[3]` is then the sole's colour).

The marks are thin ribbons laid on the top piece, in the dye of the inner layer, which a uniform has none of: the wearer's `look.cloth.colors[3]` is the token `bronze`."""
import json
import os

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

from human_cloth import RIGID, SEAM_M, paint_point, set_uv
from human_lib import bvh_of, coords, link

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
LINE, GAP, UP = 0.002, 0.002, 0.028      # a cuff line, the space between the two, and how far the lower one sits above the sleeve's end
RADIUS = 0.026                           # of the emblem's outer edge, metres
THINNEST = 0.0022                       # a line of the emblem is no thinner than this, or it sparkles
LIFT = 0.0018                            # off the cloth
SLOT = 3                                 # the dye of the inner layer


SOLE = 0.017                             # of a shoe's height from the floor


def wanted(style, trim='staff'):
    file = json.load(open(os.path.join(ROOT, 'assets', 'human-wardrobe', 'wardrobe.json'), encoding='utf-8'))
    return {**file.get('looks', {}), **file['outfits']}.get(style, {}).get('trim') == trim


def geometry():
    """The fan emblem on a unit circle, y down."""
    return json.load(open(os.path.join(ROOT, 'assets', 'emblem.json'), encoding='utf-8'))


class Ribbons:
    def __init__(self):
        self.points, self.faces = [], []

    def strip(self, one, two):
        """Two rows of points of equal length, joined by triangles."""
        base, n = len(self.points), len(one)
        self.points += list(one) + list(two)
        for i in range(n - 1):
            a, b, c, d = base + i, base + i + 1, base + n + i + 1, base + n + i
            self.faces += [(a, b, c), (a, c, d)]

    def add(self, other):
        base = len(self.points)
        self.points += other.points
        self.faces += [tuple(i + base for i in f) for f in other.faces]

    def line(self, path, width):
        """A polyline in the emblem's plane (metres) as a ribbon of this width."""
        path = np.array(path, float)
        way = np.gradient(path, axis=0)
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        side = np.c_[-way[:, 1], way[:, 0]] * width / 2
        self.strip(path + side, path - side)


def emblem_flat(g):
    """Every line of the emblem as ribbons in a plane: u to the viewer's right, v downward, metres."""
    k = RADIUS / (g['ring']['r'] + g['ring']['width'] / 2)
    r = Ribbons()
    wide = lambda w: max(w * k, THINNEST)
    turn = np.linspace(0, 2 * np.pi, 73)
    r.line(np.c_[np.cos(turn), np.sin(turn)] * g['ring']['r'] * k, wide(g['ring']['width']))
    for ray in g['rays']:
        t = np.linspace(0, 1, 8)[:, None]
        r.line(np.array([ray['x1'], ray['y1']]) * k * (1 - t) + np.array([ray['x2'], ray['y2']]) * k * t, wide(g['rayWidth']))
    cy = g['rays'][0]['y1']
    half = np.linspace(np.pi, 2 * np.pi, 37)
    for arc in g['arcs']:
        r.line(np.c_[np.cos(half) * arc['r'], cy + np.sin(half) * arc['r']] * k, wide(arc['width']))
    hub = g['hub']
    r.strip(np.c_[np.cos(half) * hub, cy + np.sin(half) * hub] * k, np.tile([0, cy * k], (len(half), 1)))
    for t in g['twin']:
        x = np.linspace(-t['halfWidth'], t['halfWidth'], 25) * k
        r.strip(np.c_[x, np.full(25, t['y'] * k)], np.c_[x, np.full(25, t['y'] * k + max(t['height'] * k, THINNEST))])
    return r


def on_chest(tree, ribbons, at):
    """The flat drawing onto the front of the jacket: rays from in front, straight back."""
    out = []
    for u, v in ribbons.points:
        hit, normal, *_ = tree.ray_cast(Vector((at[0] + u, -0.8, at[1] - v)), Vector((0, 1, 0)), 1.2)
        if hit is None:
            return None
        if normal.y > 0:
            normal = -normal
        out.append(hit + normal * LIFT)
    return out


def outward_of(run, elbow, axis):
    """For every point of a band, the way from the forearm's axis to it."""
    return [p - elbow - axis * (p - elbow).dot(axis) for edge in run for p in edge]


def on_cuff(tree, elbow, wrist, end, ribbons):
    """Two bands round the sleeve: rays from the forearm's axis outward meet the cloth round it."""
    axis = (wrist - elbow).normalized()
    across = axis.orthogonal().normalized()
    other = axis.cross(across)
    out = []
    missed, rays = 0, 0
    for k in range(2):
        low = end - UP - k * (LINE + GAP)
        run = ([], [])                       # the two edges of the band, as far as the cloth goes unbroken
        for a in np.linspace(0, 2 * np.pi, 73):
            way = across * float(np.cos(a)) + other * float(np.sin(a))
            hits = [tree.ray_cast(elbow + axis * along, way, 0.09)[0] for along in (low, low - LINE)]
            rays += 1
            if None in hits:                 # a slit at the cloth's edge: the line stops there and goes on behind it
                missed += 1
                if len(run[0]) > 1:
                    out += outward_of(run, elbow, axis)
                    ribbons.strip(*run)
                run = ([], [])
                continue
            for edge, hit in zip(run, hits):
                edge.append(hit + way * LIFT)
        if len(run[0]) > 1:
            out += outward_of(run, elbow, axis)
            ribbons.strip(*run)
    if missed > rays / 8:
        return None
    if missed:
        print(f'  staff trim: {missed} of {rays} rays of a cuff found no cloth')
    return out


def facing(points, faces, out):
    """Each triangle wound so that it faces `out` (one direction a point): the light is baked along the normal, and a ribbon turned inward came out black."""
    wound = []
    for a, b, c in faces:
        n = (points[b] - points[a]).cross(points[c] - points[a])
        wound.append((a, b, c) if n.dot(out[a]) >= 0 else (a, c, b))
    return wound


def sleeve_end(points, elbow, wrist):
    """How far from the elbow toward the wrist the sleeve reaches."""
    axis = (wrist - elbow).normalized()
    d = points - np.array(elbow)
    along = d @ np.array(axis)
    near = np.linalg.norm(d - np.outer(along, np.array(axis)), axis=1) < 0.075
    return float(np.percentile(along[near & (along > 0)], 99.0))


def piece(name, points, faces, top, weights_from, rigid):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(p) for p in points], [], faces)
    mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
    obj = link(bpy.data.objects.new(name, mesh))
    obj['slot'] = SLOT
    uv = np.array([[10.0 * SLOT + 0.2 + points[i][0], 0.5 + points[i][2]] for p in mesh.polygons for i in p.vertices])
    set_uv(obj, uv)
    colour = np.ones((len(points), 4))
    colour[:, 1], colour[:, 2] = 0.002 / SEAM_M, 0            # a seam close enough that decimation holds these points, far enough that no edge is shaded
    paint_point(obj, colour)
    groups = {}
    for i, p in enumerate(points):
        source = top.data.vertices[weights_from.find(p)[1]]
        for g in source.groups:
            group = top.vertex_groups[g.group].name
            if group not in groups:
                groups[group] = obj.vertex_groups.new(name=group)
            groups[group].add([i], g.weight, 'REPLACE')
    if rigid:
        obj.vertex_groups.new(name=f'{RIGID} {name}').add(list(range(len(points))), 1.0, 'REPLACE')
    return obj


def sole(shoes):
    """Cut the shoes level at SOLE above their lowest point and move what is under the cut to the spare dye."""
    import bmesh
    mesh = bmesh.new()
    mesh.from_mesh(shoes.data)
    level = min(v.co.z for v in mesh.verts) + SOLE
    bmesh.ops.bisect_plane(mesh, geom=[*mesh.verts, *mesh.edges, *mesh.faces], plane_co=(0, 0, level), plane_no=(0, 0, 1))
    uv = mesh.loops.layers.uv.active
    under = [f for f in mesh.faces if f.calc_center_median().z < level]
    for face in under:
        for loop in face.loops:
            loop[uv].uv.x += 10.0 * (SLOT - shoes['slot'])
    mesh.to_mesh(shoes.data)
    mesh.free()
    print(f'  sole: {len(under)} faces below z {level:.3f}')


def add(style, made, now):
    """The marks as further pieces of the outfit, or nothing."""
    if wanted(style, 'sole'):
        sole(next(o for o in made if o['slot'] == 2))
    if not wanted(style):
        return []
    top = next(o for o in made if o['slot'] == 0)
    at = coords(top.data).astype(float)
    tree = bvh_of(at, [tuple(p.vertices) for p in top.data.polygons])
    near = KDTree(len(at))
    for i, p in enumerate(at):
        near.insert(p, i)
    near.balance()
    cuffs, outward = Ribbons(), []          # a sleeve that fails gets none, and says so in the build's log
    for side in ('Left', 'Right'):
        elbow, wrist = Vector(now[f'{side}ForeArm']), Vector(now[f'{side}Hand'])
        end = sleeve_end(at, elbow, wrist)
        for higher in np.arange(0, 0.05, 0.005):      # a flared or ragged end: up the sleeve until the lines go nearly all the way round
            band = Ribbons()
            found = on_cuff(tree, elbow, wrist, end - higher, band)
            if found is not None:
                break
        else:
            print(f'  staff trim: WARNING, no cuff lines on the {side} sleeve: it is open or has left the arm')
            continue
        cuffs.add(band)
        outward += found
        print(f'  staff trim: {side} sleeve ends {1000 * ((wrist - elbow).length - end):.0f} mm short of the wrist')
    flat = emblem_flat(geometry())
    shoulder = Vector(now['LeftArm'])
    centre = (shoulder.x * 0.52, shoulder.z - 0.085)          # the wearer's left, which is +x seen from the front
    placed = on_chest(tree, flat, centre)
    if placed is None:
        raise SystemExit('staff trim: the emblem runs off the jacket')
    print(f'  staff trim: emblem {2000 * RADIUS:.0f} mm at x {centre[0]:.3f} z {centre[1]:.3f}')
    return [piece('cuff lines', cuffs.points, facing(cuffs.points, cuffs.faces, outward), top, near, False),
            piece('emblem', placed, facing(placed, flat.faces, [Vector((0, -1, 0))] * len(placed)), top, near, True)]

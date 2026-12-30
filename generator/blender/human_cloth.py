"""Garments of the hero humans: board shorts and sarong draped by Blender's cloth solver on the posed body, swimwear cut along smooth curves, and the tower's duty uniform."""
import math

import bmesh
import bpy
import numpy as np
from mathutils.kdtree import KDTree
from mathutils import Vector

from human_lib import activate, bvh_of, coords, edge_array, evaluated_coords, link, polygons, set_coords, smooth_field, vertex_normals


def outline(tree, centre, z, count, reach=0.5):
    """Distance from a vertical axis to the outermost surface at height z for `count` directions (counter-clockwise from +x)."""
    out = np.zeros(count)
    for k in range(count):
        a = 2 * math.pi * k / count
        d = Vector((math.cos(a), math.sin(a), 0))
        hit = tree.ray_cast(Vector((centre[0], centre[1], z)) + d * reach, -d, reach)
        out[k] = reach - hit[3] if hit[0] is not None else np.nan
    bad = np.isnan(out)
    if bad.all():
        return np.full(count, 0.1)
    if bad.any():
        k = np.arange(count)
        out[bad] = np.interp(k[bad], k[~bad], out[~bad], period=count)
    return out


def hull(radius):
    """Radii of the convex outline around the axis: cloth spans hollows."""
    n = len(radius)
    a = 2 * math.pi * np.arange(n) / n
    p = np.c_[radius * np.cos(a), radius * np.sin(a)]
    support = (p @ np.c_[np.cos(a), np.sin(a)].T).max(0)
    return np.array([(support / np.maximum(np.cos(a - t), 1e-3))[np.cos(a - t) > 0.2].min() for t in a])


class Drape:
    """Cloth over a moving body: the body's mesh goes from `start` to `end` while the cloth settles on it."""

    def __init__(self, faces, start, end):
        mesh = bpy.data.meshes.new('collider')
        mesh.from_pydata([tuple(v) for v in start], [], faces)
        self.collider = link(bpy.data.objects.new('collider', mesh))
        self.collider.shape_key_add(name='rest')
        self.key = self.collider.shape_key_add(name='pose')
        self.key.data.foreach_set('co', np.asarray(end, float).ravel())
        self.collider.modifiers.new('Collision', 'COLLISION')
        s = self.collider.collision
        s.thickness_outer, s.thickness_inner, s.cloth_friction = 0.003, 0.02, 6.0

    def run(self, cloth, pins, frames_pose, frames_settle, mass=0.2, bending=0.6, tension=12, shear=5, gravity=(0, 0, -9.81), quality=8, self_collide=True, friction=6.0):
        """`pins` maps a vertex index to its weight; pinned vertices follow the cloth's shape key 'follow' if it has one."""
        self.collider.collision.cloth_friction = friction
        scene = bpy.context.scene
        scene.gravity = gravity
        scene.use_gravity = True
        group = cloth.vertex_groups.new(name='Pin')
        for i, w in pins.items():
            group.add([int(i)], float(w), 'REPLACE')
        m = cloth.modifiers.new('Cloth', 'CLOTH')
        s = m.settings
        s.quality, s.mass, s.vertex_group_mass = quality, mass, 'Pin'
        s.tension_stiffness = s.compression_stiffness = tension
        s.shear_stiffness, s.bending_stiffness = shear, bending
        s.tension_damping = s.compression_damping = s.shear_damping = 8
        s.bending_damping, s.air_damping, s.pin_stiffness = 0.8, 2.0, 3.0
        c = m.collision_settings
        c.collision_quality, c.distance_min, c.use_self_collision, c.self_distance_min, c.self_friction = 5, 0.003, self_collide, 0.002, min(5, friction)
        total = frames_pose + frames_settle
        m.point_cache.frame_start, m.point_cache.frame_end = 1, total
        scene.frame_start, scene.frame_end = 1, total
        follow = cloth.data.shape_keys.key_blocks.get('follow') if cloth.data.shape_keys else None
        for key in (self.key, follow):
            if key is None:
                continue
            key.value = 0
            key.keyframe_insert('value', frame=3)
            key.value = 1
            key.keyframe_insert('value', frame=max(4, frames_pose))
        for f in range(1, total + 1):
            scene.frame_set(f)
        co = evaluated_coords(cloth)
        cloth.modifiers.remove(m)
        cloth.vertex_groups.remove(cloth.vertex_groups['Pin'])
        if cloth.data.shape_keys:
            activate(cloth)
            bpy.ops.object.shape_key_remove(all=True)
        set_coords(cloth.data, co)
        return co

    def remove(self):
        bpy.data.objects.remove(self.collider, do_unlink=True)


def push_out(obj, tree, gap, reach=0.05):
    """Move cloth that lies under the skin, or closer to it than `gap`, back over it."""
    co = coords(obj.data)
    for i in range(len(co)):
        q, n, _f, _d = tree.find_nearest(Vector(co[i]), reach)
        if q is not None:
            h = (Vector(co[i]) - q).dot(n)
            if h < gap:
                co[i] += np.array(n) * (gap - h)
    set_coords(obj.data, co)


def carried(points, rest, posed, faces, tree):
    """Where points near the skin go when the skin moves from `rest` to `posed`."""
    out = np.asarray(points, float).copy()
    for i, p in enumerate(points):
        q, _n, f, _d = tree.find_nearest(Vector(p))
        ids = list(faces[f])
        w = 1 / (np.linalg.norm(rest[ids] - np.array(q), axis=1) + 1e-4)
        out[i] += ((posed[ids] - rest[ids]) * w[:, None]).sum(0) / w.sum()
    return out


# ---------------------------------------------------------------- board shorts

N_PELVIS = 128       # vertices round the waist: 0 is +x (his left side seam), 32 the back, 64 the right side seam, 96 the front
N_GUSSET = 9         # vertices of the crotch seam between the front and back centre


def board_shorts(rest, faces, posed, joints, h, ease=(0.003, 0.014, 0.034), length=0.19, waist=0.03):
    """Two leg tubes and a hip tube on a clean quad grid round the body at rest. Returns the object, its pins (the waist rows, which follow the
    skin under them in the shape key 'follow') and the index layout for UVs, seams and the waistband."""
    tree = bvh_of(rest, faces)
    hips, n = joints['Hips'], N_PELVIS
    crotch = rest[(np.abs(rest[:, 0]) < 0.006 * h) & (rest[:, 2] > hips.z - 0.2 * h) & (rest[:, 2] < hips.z)][:, 2].min()
    z_top, z_split, z_hem = hips.z + waist * h, crotch - 0.014, crotch - length
    rows_hip, rows_leg = 18, 22
    ang = 2 * math.pi * np.arange(n) / n
    rings = []
    for r in range(rows_hip + 1):
        t = r / rows_hip
        z = z_top + (z_split + 0.016 - z_top) * t
        rad = hull(outline(tree, (0.0, hips.y), max(z, crotch + 0.004), n, 0.45))
        loose = ease[0] + (ease[1] - ease[0]) * min(1, t * 1.6)
        dip = (-0.016 * (-np.sin(ang)).clip(0) + 0.008 * np.sin(ang).clip(0)) * (1 - t)  # lower in front, higher behind
        rings.append(np.c_[(rad + loose) * np.cos(ang), hips.y + (rad + loose) * np.sin(ang), z + dip])
    verts = list(np.concatenate(rings))
    quads = [(r * n + k, r * n + (k + 1) % n, (r + 1) * n + (k + 1) % n, (r + 1) * n + k) for r in range(rows_hip) for k in range(n)]
    last, front, back = rows_hip * n, 96, 32
    fp, bp = rings[-1][front], rings[-1][back]
    gusset = []
    for g in range(1, N_GUSSET + 1):
        t = g / (N_GUSSET + 1)
        gusset.append(len(verts))
        verts.append(np.array([0, fp[1] * (1 - t) + bp[1] * t, z_split - 0.016 * math.sin(math.pi * t)]))
    legs = {}
    for side, sx in (('Left', 1), ('Right', -1)):
        # A leg's ring: half of the hip ring, then back along the gusset. It runs counter-clockwise seen from above on both sides.
        if sx > 0:
            ring = [last + k for k in (*range(front, n), *range(0, back + 1))] + gusset[::-1]
        else:
            ring = [last + k for k in range(back, front + 1)] + gusset
        m = len(ring)
        p0 = np.array([verts[i] for i in ring])
        knee, hip = joints[side + 'Leg'], joints[side + 'UpLeg']
        c0 = p0.mean(0)
        around = np.arctan2(p0[:, 1] - c0[1], p0[:, 0] - c0[0])
        # Even out the angles so the crotch corner does not crowd the inseam.
        order = np.unwrap(around)
        even = order[0] + (order[-1] - order[0]) * np.arange(m) / (m - 1)
        rows, previous = [ring], ring
        for r in range(1, rows_leg + 1):
            t = r / rows_leg
            z = z_split + (z_hem - z_split) * t
            axis = hip.lerp(knee, (hip.z - z) / (hip.z - knee.z))
            rad = hull(outline(tree, (axis.x, axis.y), z, 96, 0.15))
            a = order * (1 - 0.6 * t) + even * 0.6 * t
            rr = np.interp(a, 2 * math.pi * np.arange(96) / 96, rad, period=2 * math.pi) + ease[1] + (ease[2] - ease[1]) * t
            tube = np.c_[axis.x + rr * np.cos(a), axis.y + rr * np.sin(a), np.full(m, z)]
            slid = p0 + np.array([axis.x - c0[0], axis.y - c0[1], 0]) * t
            blend = min(1, t * 3.5)
            p = slid * (1 - blend) + tube * blend
            p[:, 2] = p0[:, 2] * (1 - t) + z_hem * t
            p[:, 0] = np.where(sx * p[:, 0] < 0.004, sx * 0.004, p[:, 0])
            row = list(range(len(verts), len(verts) + m))
            verts += list(p)
            quads += [(previous[k], previous[(k + 1) % m], row[(k + 1) % m], row[k]) for k in range(m)]
            previous = row
            rows.append(row)
        legs[side] = rows
    mesh = bpy.data.meshes.new('shorts')
    mesh.from_pydata([tuple(v) for v in verts], [], [q[::-1] for q in quads])
    obj = link(bpy.data.objects.new('shorts', mesh))
    moved = np.asarray(verts, float)
    pinned = np.arange(3 * n)
    moved[pinned] = carried(moved[pinned], rest, posed, faces, tree)
    pins = {int(i): 1.0 if i < 2 * n else 0.6 for i in pinned}
    obj.shape_key_add(name='rest')
    obj.shape_key_add(name='follow').data.foreach_set('co', moved.ravel())
    return obj, pins, dict(rows_hip=rows_hip, n=n, legs=legs, gusset=gusset, rows_leg=rows_leg)


def set_uv(obj, per_loop):
    layer = obj.data.uv_layers.get('UVMap') or obj.data.uv_layers.new(name='UVMap')
    layer.data.foreach_set('uv', np.asarray(per_loop, float).ravel())


def paint_point(obj, values):
    layer = obj.data.color_attributes.get('Color') or obj.data.color_attributes.new('Color', 'FLOAT_COLOR', 'POINT')
    layer.data.foreach_set('color', np.asarray(values, float).ravel())


SEAM_M = 0.04        # the colour's green channel is the distance to the nearest seam or edge over this many metres
RIGID = 'rigid piece'                                     # vertex group of a stiff trim piece (a badge): one weight set for all of it
BAND = 0.036         # height of the waistband


def seam_distance(points, seams, limit=SEAM_M):
    """Distance from each point to the nearest of several polylines."""
    out = np.full(len(points), limit)
    for line in seams:
        line = np.asarray(line)
        a, d = line[:-1], np.diff(line, axis=0)
        n = np.maximum((d * d).sum(1), 1e-12)
        for i, p in enumerate(points):
            t = np.clip(((p - a) * d).sum(1) / n, 0, 1)
            out[i] = min(out[i], np.sqrt((((a + d * t[:, None]) - p) ** 2).sum(1).min()))
    return out


def shorts_uv(obj, info):
    """UVs in metres of cloth (round the body, down the body), so weave and stitches have a true size on the stretched cloth too."""
    mesh, n = obj.data, info['n']
    co = coords(mesh)
    u = np.zeros(len(co))
    v = np.zeros(len(co))
    hip = np.arange((info['rows_hip'] + 1) * n).reshape(-1, n)
    girth = np.linalg.norm(np.diff(co[np.r_[hip[0], hip[0][:1]]], axis=0), axis=1).sum()
    drop = np.r_[0, np.cumsum(np.linalg.norm(np.diff(co[hip], axis=0), axis=2).mean(1))]
    u[hip] = np.arange(n)[None, :] / n * girth
    v[hip] = drop[:, None]
    seam_u = np.zeros(len(co))
    for side, rows in info['legs'].items():
        m = len(rows[0])
        step = np.linalg.norm(co[rows[4]] - co[rows[5]], axis=1).mean()
        for r, row in enumerate(rows[1:], 1):
            u[row] = np.arange(m) / m * girth * 0.62 + (2 if side == 'Left' else 3)
            v[row] = drop[-1] + r * step
    per_loop = []
    for p in mesh.polygons:
        ids = list(p.vertices)
        q = np.c_[u[ids], v[ids]]
        if q[:, 0].max() >= 2:      # a leg: the first ring belongs to the hip grid, take the row below's column
            low = [i for i in ids if u[i] >= 2]
            q = np.array([[u[min(low, key=lambda j: np.linalg.norm(co[j] - co[i]))] if u[i] < 2 else u[i], v[i]] for i in ids])
        span = girth * (0.62 if q[:, 0].max() >= 2 else 1)
        wrap = q[:, 0] < q[:, 0].max() - span / 2
        q[wrap, 0] += span
        per_loop.append(q)
    set_uv(obj, np.concatenate(per_loop))


def finish_shorts(obj, info, skin):
    """Waistband, hems, seams and the drawstring. Returns the garment meshes."""
    n = info['n']
    push_out(obj, skin, 0.0025)
    co = coords(obj.data)
    hip = np.arange((info['rows_hip'] + 1) * n).reshape(-1, n)
    top = co[hip[0]]
    lines = {'side': [co[hip[:, k]] for k in (0, 64)], 'centre': [co[hip[:, k]] for k in (96, 32)]}
    hems = []
    for side, rows in info['legs'].items():
        grid = np.array(rows)
        m = grid.shape[1]
        lines['side'].append(co[grid[:, 32]])
        inseam = co[grid[:, n // 2 + 1 + N_GUSSET // 2]]
        lines['side'].append(inseam)
        hems.append(co[np.r_[grid[-1], grid[-1][:1]]])
    low = top - np.array([0, 0, 0])
    band_row = min(range(len(hip)), key=lambda r: abs(np.linalg.norm(co[hip[r]] - top, axis=1).mean() - BAND))
    band = co[np.r_[hip[band_row], hip[band_row][:1]]]
    distance = seam_distance(co, [*lines['side'], lines['centre'][0], lines['centre'][1], *hems, band, np.r_[top, top[:1]]])
    to_hem = seam_distance(co, hems)
    in_band = np.zeros(len(co))
    in_band[hip[:band_row + 1]] = 1
    colour = np.ones((len(co), 4))
    colour[:, 1], colour[:, 2], colour[:, 3] = distance / SEAM_M, in_band, to_hem / SEAM_M
    paint_point(obj, colour)
    # The band is a doubled, gathered strip: it stands proud of the cloth below and puckers at a 9 mm pitch.
    normal = np.empty(len(co) * 3)
    obj.data.vertex_normals.foreach_get('vector', normal)
    normal = normal.reshape(-1, 3)
    lift = np.zeros(len(co))
    for r in range(band_row + 1):
        lift[hip[r]] = 0.0016 + 0.0007 * np.cos(np.arange(n) * math.pi)
    set_coords(obj.data, co + normal * lift[:, None])
    # A seam pulls the cloth in by half a millimetre.
    fold_edges(obj, 0.0026)
    subdivide(obj)
    cord = drawstring(obj, info, skin, co, normal)
    return [obj, cord]


def subdivide(obj):
    m = obj.modifiers.new('Smooth', 'SUBSURF')
    m.levels = m.render_levels = 1
    m.boundary_smooth = 'PRESERVE_CORNERS'
    activate(obj)
    bpy.ops.object.modifier_apply(modifier=m.name)
    obj.data.polygons.foreach_set('use_smooth', np.ones(len(obj.data.polygons), bool))


def fold_edges(obj, thick, depth=0.018):
    """Turn every free edge inside: the cloth has thickness at the hem and a lining that can be seen from below."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    colour = bm.verts.layers.float_color.get('Color')
    uv = bm.loops.layers.uv.active
    lining = bm.verts.layers.float.get('Lining') or bm.verts.layers.float.new('Lining')
    inward = {}
    for e in bm.edges:
        if e.is_boundary:
            f = e.link_faces[0]
            middle = f.calc_center_median()
            for v in e.verts:
                inward.setdefault(v, Vector()).__iadd__((middle - (e.verts[0].co + e.verts[1].co) / 2).normalized())
    edges = [e for e in bm.edges if e.is_boundary]
    normals = {v: v.normal.copy() for v in inward}
    for drop, inset in ((0.0006, 0.55), (0.004, 1.0), (depth, 1.0)):
        made = bmesh.ops.extrude_edge_only(bm, edges=edges)['geom']
        new = {v for v in made if isinstance(v, bmesh.types.BMVert)}
        edges = [e for e in made if isinstance(e, bmesh.types.BMEdge) and e.verts[0] in new and e.verts[1] in new]
        step_n, step_i = {}, {}
        for v in new:
            old = next(e.other_vert(v) for e in v.link_edges if e.other_vert(v) in normals and (e.other_vert(v).co - v.co).length < 1e-7)
            step_n[v], step_i[v] = normals[old], inward[old]
            v[colour] = old[colour]
            v[lining] = 1.0 if drop == depth else 0.0            # the lower levels of detail leave the lining out
        base = {}
        for v in new:
            base[v] = v.co.copy()
            direction = step_i[v].normalized() if step_i[v].length > 0 else Vector()
            v.co = v.co - step_n[v] * thick * (inset if drop < 0.003 else inset - 0.55 if drop < 0.01 else 0) + direction * drop
        for f in {f for v in new for f in v.link_faces}:
            loops = {l.vert: l for l in f.loops}
            for v, l in loops.items():
                if v in new:
                    mate = next((l2 for w, l2 in loops.items() if w not in new and (w.co - base[v]).length < 1e-7), None)
                    if mate:
                        l[uv].uv = mate[uv].uv
        normals, inward = step_n, step_i
    bm.to_mesh(obj.data)
    bm.free()


def tube(bm, points, radius, sides=7, layer=None, colour=None, value=(1, 1, 0, 1)):
    """A round cord along `points` in a frame carried along the curve, closed at both ends."""
    rings, a, run = [], None, 0.0
    for i, p in enumerate(points):
        t = (points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)]).normalized()
        a = (t.orthogonal() if a is None else a - t * a.dot(t)).normalized()
        b = t.cross(a)
        run += (points[i] - points[i - 1]).length if i else 0
        r = radius[i] if hasattr(radius, '__len__') else radius
        rings.append(([bm.verts.new(p + (a * math.cos(2 * math.pi * k / sides) + b * math.sin(2 * math.pi * k / sides)) * r) for k in range(sides)], run))
    for (r0, u0), (r1, u1) in zip(rings, rings[1:]):
        for k in range(sides):
            f = bm.faces.new((r0[k], r0[(k + 1) % sides], r1[(k + 1) % sides], r1[k]))
            if layer:
                for l, (w, uu) in zip(f.loops, ((k, u0), (k + 1, u0), (k + 1, u1), (k, u1))):
                    l[layer].uv = (w / sides, uu)
    for ring in (rings[0][0][::-1], rings[-1][0]):
        bm.faces.new(ring)
    if colour:
        for ring, _u in rings:
            for v in ring:
                v[colour] = value


def spline(points, count):
    """Catmull-Rom through the points."""
    p = [Vector(q) for q in points]
    p = [p[0] * 2 - p[1], *p, p[-1] * 2 - p[-2]]
    out = []
    for k in range(count):
        s = k / (count - 1) * (len(p) - 3)
        i = min(int(s), len(p) - 4)
        t = s - i
        a, b, c, d = p[i:i + 4]
        out.append(0.5 * ((2 * b) + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return out


def drawstring(obj, info, skin, co, normal):
    """A flat-woven cord that leaves the band through two eyelets, is tied once in a loose bow and hangs on the cloth, its ends knotted."""
    n, front = info['n'], 96
    row = 2
    tree = bvh_of(coords(obj.data), [tuple(p.vertices) for p in obj.data.polygons])
    middle = co[row * n + front]
    out = Vector(normal[row * n + front]).normalized()
    right = (Vector(co[row * n + front + 3]) - Vector(co[row * n + front - 3])).normalized()   # towards his left, +x
    down = Vector((0, 0, -1))
    down = (down - out * down.dot(out)).normalized()

    def on(x, y, lift):
        p = Vector(middle) + right * x + down * y
        hit = tree.ray_cast(p + out * 0.06, -out, 0.12)
        return (hit[0] if hit[0] is not None else p) + out * lift
    bm = bmesh.new()
    layer = bm.loops.layers.uv.new('UVMap')
    colour = bm.verts.layers.float_color.new('Color')
    r = 0.0021
    for sx in (-1, 1):
        # eyelet ring in the band, then the cord from inside it to the knot
        eye = on(sx * 0.017, 0.0, 0.0008)
        ring = [eye + (right * math.cos(a) + down * math.sin(a)) * 0.0042 for a in (2 * math.pi * k / 14 for k in range(15))]
        tube(bm, ring, 0.0011, 6, layer, colour, (1, 1, 1, 1))
        tube(bm, spline([eye - out * 0.004, eye + out * 0.0022, on(sx * 0.009, 0.004, 0.0052), on(sx * 0.002, 0.0075, 0.0062)], 12), r, 7, layer, colour)
        # a loop of the bow, dropping under its weight
        tube(bm, spline([on(sx * 0.002, 0.0075, 0.0065), on(sx * 0.016, 0.0035, 0.0085), on(sx * 0.031, 0.0105, 0.0062), on(sx * 0.029, 0.0215, 0.0036), on(sx * 0.014, 0.0185, 0.0046), on(sx * 0.002, 0.0095, 0.0068)], 30), r, 7, layer, colour)
        long = 0.105 if sx > 0 else 0.088
        end = spline([on(sx * 0.002, 0.009, 0.0062), on(sx * 0.008, 0.026, 0.0042), on(sx * (0.013 if sx > 0 else 0.009), 0.055, 0.0028), on(sx * 0.016, long, 0.0030)], 22)
        tube(bm, end, r, 7, layer, colour)
        tip = end[-1]
        tube(bm, [tip - down * 0.0035, tip - down * 0.001, tip + down * 0.003, tip + down * 0.0055], [r * 1.1, r * 1.75, r * 1.7, r * 0.9], 8, layer, colour)
        tube(bm, [tip + down * 0.005, tip + down * 0.013], [r * 0.9, r * 1.5], 7, layer, colour)
    tube(bm, spline([on(-0.0052, 0.0085, 0.0074), on(0, 0.0055, 0.0096), on(0.0052, 0.0085, 0.0074), on(0.001, 0.0125, 0.0078)], 12), r * 1.35, 8, layer, colour)
    mesh = bpy.data.meshes.new('cord')
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
    return link(bpy.data.objects.new('cord', mesh))


# ---------------------------------------------------------------- swimwear cut from the body's surface

def smooth_min(*fields, k=0.006):
    out = fields[0]
    for f in fields[1:]:
        h = np.clip(0.5 + 0.5 * (f - out) / k, 0, 1)
        out = f * (1 - h) + out * h - k * h * (1 - h)
    return out


def cut(name, body, rest, posed, field, gap=0.0014, smoothing=10, bridge=0.5):
    """The part of the posed skin where `field` (metres, at rest) is positive, cut exactly along its zero line, lifted off the skin and relaxed so that it spans hollows
    the way stretched cloth does. Returns the object and its border loops."""
    bm = bmesh.new()
    made, crossing = {}, {}

    def corner(i):
        if i not in made:
            made[i] = bm.verts.new(posed[i])
        return made[i]

    def edge(i, j):
        key = (min(i, j), max(i, j))
        if key not in crossing:
            a, b = key
            t = field[a] / (field[a] - field[b])
            t = 0.0 if t < 0.12 else 1.0 if t > 0.88 else t
            crossing[key] = corner(a) if t == 0 and field[a] >= 0 else corner(b) if t == 1 and field[b] >= 0 else bm.verts.new(posed[a] * (1 - t) + posed[b] * t)
        return crossing[key]
    for p in body.data.polygons:
        ids = list(p.vertices)
        f = field[ids]
        if (f <= 0).all():
            continue
        ring = []
        for k, i in enumerate(ids):
            j = ids[(k + 1) % len(ids)]
            if field[i] > 0:
                ring.append(corner(i))
            if (field[i] > 0) != (field[j] > 0):
                ring.append(edge(i, j))
        ring = [v for k, v in enumerate(ring) if v is not ring[k - 1]]
        if len(set(ring)) >= 3:
            try:
                bm.faces.new(ring)
            except ValueError:
                pass
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0008)
    for v in [v for v in bm.verts if not v.link_faces]:
        bm.verts.remove(v)
    bm.normal_update()
    skin = bvh_of(posed, [tuple(p.vertices) for p in body.data.polygons])
    border = {v for v in bm.verts if v.is_boundary}
    for step in range(smoothing):
        move = {}
        for v in bm.verts:
            near = [e.other_vert(v) for e in v.link_edges if v not in border or e.is_boundary]
            if near:
                move[v] = v.co.lerp(sum((w.co for w in near), Vector()) / len(near), 0.5 if v not in border else 0.4)
        for v, co in move.items():
            q, n, _f, _d = skin.find_nearest(co, 0.05)
            h = (co - q).dot(n)
            # out over a hollow only part of the way: lycra follows the body more than it spans it
            v.co = q + n * max(gap, gap + (h - gap) * (bridge if v not in border else 0.0))
    bm.normal_update()
    loops, todo = [], {e for e in bm.edges if e.is_boundary}
    while todo:
        e = todo.pop()
        line, at = [e.verts[0], e.verts[1]], e.verts[1]
        while True:
            step = next((x for x in at.link_edges if x in todo), None)
            if step is None:
                break
            todo.remove(step)
            at = step.other_vert(at)
            line.append(at)
        loops.append([v.co.copy() for v in line])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
    return link(bpy.data.objects.new(name, mesh)), [l for l in loops if len(l) > 8]


def even_line(points, step=0.005, rounds=2, closed=True):
    """A line through the points, smoothed and evenly spaced."""
    p = np.array([tuple(q) for q in points])
    if closed and np.linalg.norm(p[0] - p[-1]) > 1e-6:
        p = np.r_[p, p[:1]]
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(6, int(length[-1] / step))
    p = np.c_[[np.interp(np.linspace(0, length[-1], n + 1), length, p[:, k]) for k in range(3)]].T
    for _ in range(rounds * 4):
        q = p.copy()
        q[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        if closed:
            q[0] = q[-1] = (p[-2] + 2 * p[0] + p[1]) / 4
        p = q
    return [Vector(v) for v in p]


def wrap_uv(obj, axis, radius=0.15):
    """UVs in metres round an upright axis, for pieces that lie on the body."""
    co = coords(obj.data)
    u = np.arctan2(co[:, 0] - axis[0], -(co[:, 1] - axis[1])) * radius
    per = []
    for p in obj.data.polygons:
        ids = list(p.vertices)
        q = np.c_[u[ids], co[ids, 2]]
        if np.ptp(q[:, 0]) > math.pi * radius:
            q[q[:, 0] < 0, 0] += 2 * math.pi * radius
        per.append(q)
    q = np.concatenate(per)
    set_uv(obj, q - [q[:, 0].min() - 0.1, q[:, 1].min() - 0.1])


class Trim:
    """Bindings, straps, cords and bows of one garment, gathered in one mesh."""

    def __init__(self):
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new('UVMap')
        self.colour = self.bm.verts.layers.float_color.new('Color')

    def cord(self, points, radius, sides=6):
        tube(self.bm, points, radius, sides, self.uv, self.colour)

    def bow(self, at, out, right, size=1.0, r=0.0017, tails=(0.07, 0.085), tree=None):
        """A cord tied in a bow on the surface: two loops, two tails, the knot."""
        down = out.cross(right).normalized()
        if down.z > 0:
            down = -down

        def on(x, y, lift):
            p = at + right * x * size + down * y * size
            if tree:
                hit = tree.ray_cast(p + out * 0.05, -out, 0.12)
                if hit[0] is not None:
                    p = hit[0]
            return p + out * lift
        for sx, tail in zip((-1, 1), tails):
            self.cord(spline([on(0, 0, 0.004), on(sx * 0.014, -0.004, 0.0065), on(sx * 0.030, 0.006, 0.005), on(sx * 0.026, 0.019, 0.003), on(sx * 0.011, 0.014, 0.004), on(0, 0.002, 0.005)], 22), r)
            self.cord(spline([on(0, 0, 0.0045), on(sx * 0.007, 0.018, 0.003), on(sx * 0.010, tail * 0.55 / size, 0.0022), on(sx * 0.016, tail / size, 0.0022)], 16), r)
        self.cord(spline([on(-0.004, 0, 0.005), on(0, -0.003, 0.0078), on(0.004, 0.001, 0.005), on(0, 0.004, 0.006)], 8), r * 1.3)

    def leaf(self, start, along, side, out, length, w0, w1, pleats, tree=None, droop=0.5):
        """A free end of cloth: pleated where it leaves the knot, opening towards a slanted end."""
        rows, cols, grid = 14, 10, []
        p, d = start.copy(), along.normalized()
        for i in range(rows + 1):
            t = i / rows
            w = w0 + (w1 - w0) * t ** 0.8
            row = []
            for k in range(cols + 1):
                x = (k / cols - 0.5)
                wave = math.sin(x * math.pi * 2 * pleats + 0.6) * (0.0065 * (1 - 0.35 * t))
                q = p + side * x * w + out * (wave + 0.004 * (1 - t)) + d * (x * 0.035 * t)
                if tree:
                    hit, n, _f, _d = tree.find_nearest(q, 0.04)
                    if hit is not None and (q - hit).dot(n) < 0.003:
                        q = hit + n * 0.003
                v = self.bm.verts.new(q)
                v[self.colour] = (1, min(1, min(k, cols - k) / cols * w / SEAM_M + 0.02), 0, min(1, (1 - t) * length / SEAM_M + 0.02))
                row.append(v)
            grid.append(row)
            d = (d + Vector((0, 0, -1)) * droop * 0.22).normalized()
            p += d * (length / rows)
        for i, (a, b) in enumerate(zip(grid, grid[1:])):
            for k in range(cols):
                f = self.bm.faces.new((a[k], a[k + 1], b[k + 1], b[k]))
                for l, (kk, ii) in zip(f.loops, ((k, i), (k + 1, i), (k + 1, i + 1), (k, i + 1))):
                    l[self.uv].uv = (0.2 + kk / cols * w1, 0.2 + ii / rows * length)
                f.normal_update()
                if f.normal.dot(out) < 0:
                    f.normal_flip()

    def finish(self, name):
        mesh = bpy.data.meshes.new(name)
        self.bm.normal_update()
        self.bm.to_mesh(mesh)
        self.bm.free()
        mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
        return link(bpy.data.objects.new(name, mesh))


def swimwear(human, rest, posed, faces, joints, top=True, briefs=True, low=0.0):
    """A triangle top tied at the nape and the back, and tie-side briefs. Returns [cloth, trim]."""
    body, s = human.body, human.scale
    tree, skin = bvh_of(rest, faces), bvh_of(posed, faces)
    chest, hips, neck = joints['Spine2'], joints['Hips'], joints['Neck']
    trunk = np.zeros(len(rest), bool)
    trunk[np.unique(np.concatenate([np.array(f) for f in faces]))] = True
    x, y, z = rest.T
    trim, pieces = Trim(), []
    move = lambda points: [Vector(p) for p in carried([tuple(p) for p in points], rest, posed, faces, tree)]

    def settle(points, lift):
        """Points on the posed skin, `lift` above it."""
        out = []
        for p in points:
            q, n, _f, _d = skin.find_nearest(Vector(p), 0.06)
            out.append(q + n * lift if q is not None else Vector(p))
        return out
    if top:
        centre = (chest.x, chest.y + 0.01 * s)
        zone = trunk & (np.abs(x) > 0.045 * s) & (z > chest.z - 0.06 * s) & (z < neck.z - 0.06 * s)
        reach = 0.13 * s
        arc = np.arctan2(np.abs(x - centre[0]), -(y - centre[1])) * reach
        tip = np.flatnonzero(zone)[np.argmin(y[zone])]
        bust_a, bust_z = arc[tip], z[tip]
        under = bust_z - 0.056 * s
        apex, inner, outer = np.array([bust_a * 0.78, bust_z + 0.098 * s]), np.array([0.002 * s, under]), np.array([bust_a + 0.066 * s, under + 0.004 * s])
        print(f'  bust at arc {bust_a:.3f}, height {bust_z:.3f}')

        def side(a, b, bulge):
            d = (b - a) / np.linalg.norm(b - a)
            t = np.clip(((arc - a[0]) * d[0] + (z - a[1]) * d[1]) / np.linalg.norm(b - a), 0, 1)
            return (arc - a[0]) * d[1] - (z - a[1]) * d[0] + bulge * 4 * t * (1 - t) * s
        field = smooth_min(side(apex, outer, 0.010)*-1 if side(apex, outer, 0)[tip] < 0 else side(apex, outer, 0.010), side(inner, apex, 0.004)*-1 if side(inner, apex, 0)[tip] < 0 else side(inner, apex, 0.004), z - under)
        field[~trunk | (np.abs(np.arctan2(x - centre[0], -(y - centre[1]))) > 1.9)] = -0.02
        cups, loops = cut('top', body, rest, posed, field, gap=0.0014, smoothing=4, bridge=0.08)
        pieces.append((cups, loops))
        # the band under the bust runs through a channel in the cups and is tied at the back
        ring = []
        for k in range(73):
            a = 2 * math.pi * k / 72 + math.pi / 2
            d = Vector((math.cos(a), math.sin(a), 0))
            hz = under + 0.0015 + 0.010 * s * max(0, math.sin(a))
            hit = tree.ray_cast(Vector((centre[0], centre[1], hz)) + d * 0.4, -d, 0.4)
            ring.append(hit[0] if hit[0] is not None else Vector((centre[0], centre[1], hz)) + d * 0.1)
        trim.cord(settle(even_line(move(ring), 0.007, 1), 0.0026), 0.0021)
        for sx in (1, -1):
            a = apex[0] / reach
            path = []
            for ang, hz in ((a * 1.02, apex[1] - 0.032 * s), (a, apex[1] - 0.008 * s), (a * 0.97, apex[1] + 0.028 * s), (0.82, neck.z - 0.020 * s), (1.35, neck.z + 0.010 * s), (2.1, neck.z + 0.030 * s), (2.75, neck.z + 0.036 * s), (3.12, neck.z + 0.036 * s)):
                axis = Vector((centre[0], centre[1] if hz < neck.z - 0.03 * s else neck.y + 0.012 * s, hz))
                d = Vector((sx * math.sin(ang), -math.cos(ang), 0))
                hit = tree.ray_cast(axis + d * 0.3, -d, 0.3)
                path.append(hit[0] if hit[0] is not None else axis + d * 0.06)
            path = [Vector(p) for p in spline(path, 60)]
            line = even_line(move(path), 0.007, 2, closed=False)
            trim.cord([p + (q - p) * min(1, 0.0 + i / 5) for i, (p, q) in enumerate(zip(settle(line, -0.001), settle(line, 0.0022)))], 0.0021)
        for point, size in ((ring[0], 1.0), (path[-1], 0.8)):
            q, n, _f, _d = skin.find_nearest(move([point])[0])
            right = Vector((1, 0, 0))
            right = (right - n * right.dot(n)).normalized()
            trim.bow(q + n * 0.002, n, right, size, tree=skin)
    if briefs:
        thigh = np.flatnonzero(trunk & (np.abs(x) < 0.006 * s) & (z > hips.z - 0.2) & (z < hips.z))
        crotch = z[thigh].min()
        half = np.abs(x[trunk & (np.abs(z - hips.z) < 0.02)]).max()
        front = ramp01((hips.y - 0.01 - y) / (0.06 * s) + 0.5)
        waist = hips.z - 0.012 * s - low - 0.028 * s * front * np.exp(-(x / (0.09 * s)) ** 2) + 0.016 * s * (1 - front)
        level = np.clip((z - crotch) / (hips.z - 0.058 * s - crotch), 0, 1)
        wide = (0.024 + 0.010 * (1 - front)) * s
        lateral = wide + (half * 1.02 - wide) * np.where(front > 0.5, level ** 1.12, level ** 0.62) * 1.0
        lateral = wide + (half * 1.02 - wide) * (level ** 1.12 * front + level ** 0.62 * (1 - front))
        field = smooth_min(waist - z, (lateral - np.abs(x)) * 0.75, k=0.004)
        field[~trunk | (z < crotch - 0.03)] = -0.02
        pieces.append(cut('briefs', body, rest, posed, field, smoothing=8, bridge=0.35))
        for sx in (1, -1):
            side_at = Vector((sx * half, hips.y + 0.005, hips.z - 0.030 * s))
            q, n, _f, _d = skin.find_nearest(move([side_at])[0])
            right = Vector((0, 1, 0))
            right = (right - n * right.dot(n)).normalized()
            trim.bow(q + n * 0.002, n, right, 0.9, tails=(0.06, 0.075), tree=skin)
    made = []
    for obj, loops in pieces:
        lines = [even_line(l, 0.005, 2) for l in loops]
        for l in lines:
            trim.cord(settle(l, 0.0017), 0.0021, 6)
        co = coords(obj.data)
        colour = np.ones((len(co), 4))
        colour[:, 1] = seam_distance(co, [[tuple(p) for p in l] for l in lines]) / SEAM_M
        colour[:, 2] = 0
        paint_point(obj, colour)
        wrap_uv(obj, (hips.x, hips.y))
        fold_edges(obj, 0.0012, 0.004)
        made.append(obj)
    activate(*made)
    if len(made) > 1:
        bpy.ops.object.join()
    made[0].name = 'suit'
    return [made[0], trim.finish('trim')]


def ramp01(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- the lifeguard's suit

def opening(across, down, width, depth, power):
    """Metres outside a rounded opening `width` wide at its top and `depth` deep, by how far a point lies from its middle and below its top."""
    u, v = np.maximum(np.abs(across), 0) / width, np.maximum(down, 0) / depth
    r = np.maximum((u ** power + v ** power) ** (1 / power), 1e-3)
    slope = np.hypot((u / r) ** (power - 1) / width, (v / r) ** (power - 1) / depth)
    return (r - 1) / np.maximum(slope, 1e-3)


def lined(obj, skin, loops, gap, rounds=80, most=0.010, even=()):
    """Lay stretch cloth with a lining on the smoothed body: it follows the large forms, spans the hollows between them and shows nothing small. Along its borders, where
    skin is left beside it, it rests on the skin itself. Round the points in `even` a moulded lining makes one plain curve of it."""
    co, edges = coords(obj.data), edge_array(obj.data)
    rim = seam_distance(co, [[tuple(p) for p in l] for l in loops], limit=0.06)
    base, normal = np.empty_like(co), np.empty_like(co)
    for i, p in enumerate(co):
        q, n, _f, _d = skin.soft.find_nearest(Vector(p))
        base[i], normal[i] = q, n
    normal = smooth_field(normal, edges, len(co), 4)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    share = np.clip((rim - 0.003) / 0.024, 0, 1)
    share = (share * share * (3 - 2 * share))[:, None]
    laid = co * (1 - share) + (base + normal * gap) * share
    start, count = laid.copy(), np.maximum(np.bincount(edges.ravel(), minlength=len(co)), 1)[:, None]
    for _ in range(rounds):
        total = np.zeros_like(laid)
        np.add.at(total, edges[:, 0], laid[edges[:, 1]])
        np.add.at(total, edges[:, 1], laid[edges[:, 0]])
        out = np.einsum('ij,ij->i', total / count - laid, normal)
        # pulled taut: a hollow fills readily, a hump gives way little
        laid = laid + normal * (np.where(out > 0, 0.5, 0.08) * out * share[:, 0])[:, None]
        high = np.einsum('ij,ij->i', laid - start, normal)
        laid = laid - normal * np.maximum(high - most, 0)[:, None]
    for at in even:                                    # one plain curve (a quadric through what lies round the place) instead of what the body does there
        d = np.linalg.norm(co - at, axis=1)
        out = normal[d < 0.045].mean(0)
        out /= np.linalg.norm(out)
        a = np.cross(out, (0, 0, 1))
        a /= np.linalg.norm(a)
        u, v, h = (laid - at) @ a, (laid - at) @ np.cross(a, out), (laid - at) @ out
        r = np.hypot(u, v)
        fit = (r > 0.016) & (r < 0.048) & (d < 0.070)
        terms = np.c_[np.ones(len(u)), u, v, u * u, u * v, v * v]
        plain = terms @ np.linalg.lstsq(terms[fit], h[fit], rcond=None)[0]
        w = ramp01((0.046 - r) / 0.024) * (d < 0.070) * share[:, 0]
        laid = laid + np.outer((plain - h) * w, out)
    for i in np.flatnonzero(rim < 0.020):
        q, n, _f, _d = skin.tree.find_nearest(Vector(laid[i]))
        h = (Vector(laid[i]) - q).dot(n)
        if h < gap:
            laid[i] += np.array(n) * (gap - h)
    set_coords(obj.data, laid)
    return rim


def on_surface(tree, at, out, right, up):
    """A chart of the cloth round `at`: (x, y, lift) in metres to a point on it, for prints and badges."""
    def place(x, y, lift):
        p = at + right * x + up * y
        hit = tree.ray_cast(p + out * 0.05, -out, 0.10)
        return (hit[0] + hit[1] * lift) if hit[0] is not None else p + out * lift
    return place


def ribbon(trim, place, line, half, lift, across=2, mark=1):
    """A printed line of even width along `line`, a list of (x, y). `mark` goes into the colour's alpha: 0.5 fades from afar ."""
    p = np.asarray(line, float)
    d = np.gradient(p, axis=0)
    side = np.c_[-d[:, 1], d[:, 0]] / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    sheet(trim, [[place(*(q + s * half * (2 * k / across - 1)), lift) for k in range(across + 1)] for q, s in zip(p, side)], mark)


def sheet(trim, grid, mark=1):
    """Faces between rows of points, wound to face the way of the surface below them (the grid's rows run along x, its columns to the left of them)."""
    rows = [[trim.bm.verts.new(p) for p in row] for row in grid]
    for row in rows:
        for v in row:
            v[trim.colour] = (1, 1, 0, mark)
    for a, b in zip(rows, rows[1:]):
        for k in range(len(a) - 1):
            f = trim.bm.faces.new((a[k], b[k], b[k + 1], a[k + 1]))
            for l in f.loops:
                l[trim.uv].uv = (0.2 + l.vert.co.x + l.vert.co.y, 0.2 + l.vert.co.z)


def solid(trim, place, outline, heights, inset=None):
    """A moulded piece: the closed `outline` (x, y) raised through `heights` (metres), each drawn in by its `inset`, closed on top."""
    p, inset = np.asarray(outline, float), inset or [0] * len(heights)
    middle, rings = p.mean(0), []
    for h, i in zip(heights, inset):
        way = p - middle
        q = middle + way * (1 - i / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6))
        rings.append([trim.bm.verts.new(place(x, y, h)) for x, y in q])
    for ring in rings:
        for v in ring:
            v[trim.colour] = (1, 1, 0, 1)
    n = len(p)
    for a, b in zip(rings, rings[1:]):
        for k in range(n):
            trim.bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
    trim.bm.faces.new(rings[-1])
    for ring in rings:
        for v in ring:
            for l in v.link_loops:
                l[trim.uv].uv = (0.2 + v.co.x + v.co.y, 0.2 + v.co.z)


def rounded(width, height, radius, corner=6):
    """A rounded rectangle, counter-clockwise."""
    out = []
    for cx, cy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for k in range(corner + 1):
            a = math.radians(a0 + 90 * k / corner)
            out.append((cx * (width / 2 - radius) + radius * math.cos(a), cy * (height / 2 - radius) + radius * math.sin(a)))
    return out


def rigid(obj, name):
    obj.vertex_groups.new(name=f'{RIGID} {name}').add(list(range(len(obj.data.vertices))), 1.0, 'REPLACE')
    return obj


def lifeguard_suit(human, rest, posed, faces, joints, now):
    """A lined one-piece for work in the water: scoop neck, 38 mm straps that run together between the shoulder blades, a high leg; our roundel on the left hip and a
    watch. Sets human.under, the skin it covers. Returns [suit, light pieces, dark pieces, bronze pieces], one per dye."""
    body, s = human.body, human.scale
    J = {k: np.array(v) for k, v in joints.items()}
    hips, neck, arm = J['Hips'], J['Neck'], (np.abs(J['LeftArm']) + np.abs(J['RightArm'])) / 2
    skin = OnSkin(body, rest, posed, rounds=160)
    trunk = np.zeros(len(rest), bool)
    trunk[np.unique(np.concatenate([np.array(f) for f in faces]))] = True
    x, y, z = rest.T
    ax = np.abs(x)
    limb = arm_weight(body, 'Left') + arm_weight(body, 'Right')
    pit = z[(limb > 0.3) & (limb < 0.6) & (z > arm[2] - 0.16 * s)].min()
    crotch = z[trunk & (ax < 0.006 * s) & (z > hips[2] - 0.2) & (z < hips[2])].min()
    waist = trunk & (np.abs(z - (pit - 0.02 * s)) < 0.008)
    side, half = ax[waist].max(), ax[trunk & (np.abs(z - hips[2]) < 0.02)].max()
    top = neck[2] + 0.030 * s
    front = ramp01((neck[1] - y) / (0.05 * s) + 0.5)
    inner, outer = 0.45 * arm[0], 0.45 * arm[0] + 0.038 * s
    # An athletic back: behind, the straps draw together below the shoulders and part again into the sides, so that the blades are free to move.
    drawn = 0.046 * s * (1 - front) * ramp01((top - z - 0.030 * s) / (0.085 * s))
    scoop = opening(x, top - z, inner - 0.6 * drawn, (0.112 + 0.080 * front) * s, 2.3 + 1.0 * front)
    # the armhole: an opening whose middle is the side of the chest, cut a little deeper into the back's edge than the front's
    hole = opening(np.maximum(side - ax, 0), top - z, side - outer + drawn, top - (pit - (0.016 + 0.050 * (1 - front)) * s), 2.6)
    low = ramp01((hips[1] - 0.008 * s - y) / (0.07 * s) + 0.5)
    level = np.clip((z - crotch) / (hips[2] + 0.068 * s - crotch), 0, 1.4)
    lateral = lambda wide, power: wide * s + (half * 1.02 - wide * s) * level ** power
    leg = (lateral(0.033, 1.13) * low + lateral(0.052, 0.36) * (1 - low) - ax) * 0.75
    field = smooth_min(scoop, hole, leg, z - crotch + 0.007 * s, k=0.006)
    field[~trunk | (z > neck[2] + 0.075 * s)] = -0.02                        # the head is no limb, but no suit goes there
    print(f'  suit: armpit {pit:.3f}, crotch {crotch:.3f}, side {side:.3f}, hip {half:.3f}, strap {inner:.3f} to {outer:.3f}')
    suit, loops = cut('suit', body, rest, posed, field, gap=0.0013, smoothing=13, bridge=0.53)
    subdivide(suit)                                   # a clean edge and a stitch line need finer points than the skin has
    lines = [even_line(l, 0.005, 2) for l in loops]
    human.rim = np.array([tuple(p) for l in lines for p in l])
    border = seam_distance(posed, [[tuple(p) for p in l] for l in lines], limit=0.03)
    human.under = (field > 0.003) & (border > 0.005)
    human.sink = 0.0030 * s * ramp01((border - 0.0015) / 0.005) * (field > 0)      # the ring of skin that stays under the border lies deeper, or a swinging arm brings it through the cloth
    print(f'  suit: {len(suit.data.vertices)} points, borders {[round(sum((b - a).length for a, b in zip(l, l[1:])), 2) for l in loops]}')
    bust = [int(i[np.argmin(posed[i, 1])]) for i in (np.flatnonzero(trunk & (x * w > 0.04 * s) & (z > pit - 0.12 * s) & (z < pit + 0.05 * s)) for w in (1, -1))]
    middle = np.flatnonzero(trunk & (ax < 0.012 * s) & (y < hips[1]) & (z > hips[2] + 0.02 * s) & (z < hips[2] + 0.17 * s))
    navel = middle[np.argmax((posed[middle] - np.array([tuple(skin.soft.find_nearest(Vector(posed[i]))[0]) for i in middle]))[:, 1])]      # deepest behind the smooth form
    edge = lined(suit, skin, loops, 0.0019 * s, even=[posed[i] for i in (*bust, navel)])
    at_rest = skin.trace(coords(suit.data))[0]
    seam = np.where((at_rest[:, 2] < pit - 0.03) & (at_rest[:, 2] > hips[2]), np.abs(at_rest[:, 1] - J['Spine1'][1]), SEAM_M)
    # Where each strap is sewn to the front, a little aslant.
    across = np.abs(at_rest[:, 0])
    joined = np.abs(at_rest[:, 2] - (pit + 0.030 * s) - 0.35 * (across - (inner + outer) / 2))
    seam = np.minimum(seam, np.where((at_rest[:, 1] < neck[1] - 0.02) & (np.abs(joined) < 0.02), joined, SEAM_M))
    thread_paint(suit, seam, edge)                    # the band round every opening is drawn by its distance from there (materials.ts, BOUND)
    wrap_uv(suit, (hips[0], hips[1]))
    fold_edges(suit, 0.0012, 0.005)
    # The elastic round every opening, a flat roll in the suit's own cloth.
    binding = Trim()
    for l in lines:
        path = []
        for p in even_line(l, 0.004, 1):
            q, n, _f, _d = skin.tree.find_nearest(p, 0.03)
            path.append(q + n * 0.0016)
        binding.cord(even_line(path, 0.004, 1), 0.0017, 7)
    light, dark, bronze = Trim(), Trim(), Trim()
    cloth = bvh_of(np.r_[posed, coords(suit.data)], [f for f in skin.faces if not all(human.under[i] for i in f)] + [tuple(i + len(posed) for i in p.vertices) for p in suit.data.polygons])
    carry = lambda p: Vector(carried([tuple(p)], rest, posed, skin.faces, bvh_of(rest, skin.faces))[0])

    # The badge: a small cream disc, on it in gold a sun that rises over the water.
    hip = carry((0.50 * half, hips[1] - 0.06 * s, hips[2] + 0.082 * s))
    at, out, _f, _d = cloth.find_nearest(hip)
    right = (Vector((0, 0, 1)).cross(out)).normalized()                       # to the right of somebody who looks at it
    chart, R = on_surface(cloth, at, out, right, out.cross(right).normalized()), 0.021
    turn = [2 * math.pi * k / 48 for k in range(49)]
    sheet(light, [[chart(r * math.cos(a), r * math.sin(a), 0.0016) for r in np.linspace(R, 0.0005, 6)] for a in turn])
    level_ = -0.0035                                                         # the horizon
    ribbon(bronze, chart, [(0.90 * R * math.cos(a), 0.90 * R * math.sin(a)) for a in turn], 0.0008, 0.0023, mark=0.5)
    sheet(bronze, [[chart(r * math.cos(a), level_ + r * math.sin(a), 0.0023) for r in np.linspace(0.0076, 0.0002, 4)] for a in np.linspace(0, math.pi, 25)])
    for k in range(7):
        a = math.pi * (k + 0.5) / 7
        far = 0.0158
        ribbon(bronze, chart, [(math.cos(a) * r, level_ + math.sin(a) * r) for r in np.linspace(0.0095, far, 5)], 0.0012, 0.0023, mark=0.5)
    for h, reach in ((-0.0060, 0.0140), (-0.0102, 0.0098)):
        ribbon(bronze, chart, [(u, h + 0.0005 * math.sin(u / 0.0070 * 2 * math.pi)) for u in np.linspace(-reach, reach, 40)], 0.0010, 0.0023, mark=0.5)

    # Her whistle and its cord hang free and are drawn at run time.
    # The watch: a strap round the wrist and a square digital case on its back.
    wrist, elbow, knuckle = Vector(now['LeftHand']), Vector(now['LeftForeArm']), Vector(now['LeftHandMiddle1'])
    along = (wrist - elbow).normalized()
    centre = wrist - along * 0.030 * s
    index, little = Vector(now['LeftHandIndex1']), Vector(now['LeftHandPinky1'])
    face_out = (index - little).cross(knuckle - wrist).normalized()             # out of the back of the hand
    face_out = (face_out - along * face_out.dot(along)).normalized()
    if face_out.dot(Vector((1, 0, 0))) < 0 and abs(face_out.x) > 0.3:
        face_out = -face_out
    across = along.cross(face_out).normalized()

    def round_wrist(a, w, lift):
        d = face_out * math.cos(a) + across * math.sin(a)
        o = centre + along * w
        hit = skin.tree.ray_cast(o + d * 0.09, -d, 0.09)
        r = (hit[0] - o).length if hit[0] is not None else 0.026
        return o + d * (r + lift)
    watch, steps = Trim(), 56
    profile = ((-0.0090, 0.0004), (-0.0092, 0.0018), (-0.0070, 0.0026), (0.0, 0.0028), (0.0070, 0.0026), (0.0092, 0.0018), (0.0090, 0.0004))
    sheet(watch, [[round_wrist(2 * math.pi * k / steps, w, h) for w, h in profile] for k in range(steps + 1)])
    top_at = max((round_wrist(0, w, 0) - centre).dot(face_out) for w in (-0.012, 0, 0.012))
    case = lambda px, py, h: centre + face_out * (top_at + h) + across * px + along * py
    # A black resin case, 40 mm round the wrist and 37 along the arm: a raised bezel round the sunken glass, two buttons on either side, the strap let in at both ends.
    solid(watch, case, rounded(0.0400, 0.0370, 0.0055), [-0.0030, 0.0020, 0.0078, 0.0094, 0.0094, 0.0084], [0.0018, 0, 0, 0.0014, 0.0050, 0.0054])
    for side in (-1, 1):
        for w in (-0.0100, 0.0100):
            solid(watch, lambda px, py, h: case(w + px, side * 0.0188 + py, 0.0045 + h), rounded(0.0050, 0.0024, 0.0008, 2), [-0.0016, 0.0016], [0.0004, 0.0004])
        solid(watch, lambda px, py, h: case(side * 0.0200 + px, py, h), rounded(0.0070, 0.0210, 0.0020, 2), [-0.0040, 0.0040], [0, 0.0012])
    # The time in seven strokes a figure, read by the wearer: 10:42.
    dial, strokes = Trim(), {'0': 'abcdef', '1': 'bc', '2': 'abged', '4': 'fgbc'}
    wide, tall = 0.0021, 0.0033
    ends = {'a': (-wide, tall, wide, tall), 'b': (wide, tall, wide, 0), 'c': (wide, 0, wide, -tall), 'd': (-wide, -tall, wide, -tall), 'e': (-wide, 0, -wide, -tall), 'f': (-wide, tall, -wide, 0), 'g': (-wide, 0, wide, 0)}
    for digit, x0 in zip('1042', (-0.0095, -0.0037, 0.0037, 0.0095)):
        for x1, y1, x2, y2 in (ends[k] for k in strokes[digit]):
            ribbon(dial, lambda px, py, h: case(-py, px, 0.0085 + h), [(x0 + x1 * 0.86, y1 * 0.92), (x0 + x2 * 0.86, y2 * 0.92)], 0.00038, 0, 1)
    watch, dial = rigid(watch.finish('watch'), 'watch'), rigid(dial.finish('dial'), 'watch')
    light, dark, bronze = light.finish('light'), dark.finish('dark'), bronze.finish('bronze')
    for obj in (watch, dial, light, dark, bronze):                      # sheets and solids are wound by hand: settle which way is out
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        if obj is watch:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        elif obj in (dark, bronze, dial):
            bm.normal_update()
            for f in bm.faces:
                want = face_out if obj is dial else skin.tree.find_nearest(f.calc_center_median())[1]
                if f.normal.dot(want) < 0:
                    f.normal_flip()
        else:
            bm.normal_update()
            for f in bm.faces:                                              # the roundel's field; the bindings are wound right already
                if (f.calc_center_median() - hip).length < 2 * R and f.normal.dot(skin.tree.find_nearest(f.calc_center_median())[1]) < 0:
                    f.normal_flip()
        bm.normal_update()
        bm.to_mesh(obj.data)
        bm.free()
    for a, b in ((dark, (watch,)), (light, (dial,)), (suit, (binding.finish('binding'),))):
        activate(a, *b)
        bpy.ops.object.join()
    return [suit, light, dark, bronze]


# ---------------------------------------------------------------- the sarong

def sarong(human, posed, faces, joints, length=0.50, knot_at=-58.0, overlap=70.0):
    """A wrap of light cotton: one and a fifth turns round the hips, knotted over her left hip, falling in folds from the rolled waist. Returns [wrap, knot]."""
    s, skin = human.scale, bvh_of(posed, faces)
    hips = joints['Hips']
    nu, nv = 168, 58
    end = math.radians(knot_at) + 2 * math.pi
    begin = end - 2 * math.pi - math.radians(overlap)
    angle = np.linspace(begin, end, nu)
    z_top = hips.z + 0.020 * s
    shear = np.array([hips.x, hips.y])
    rng = np.random.default_rng(11)
    lobes = sum(a * np.sin(n * angle + p) for n, a, p in zip((5, 8, 13, 19), (1.0, 0.9, 0.5, 0.25), rng.uniform(0, 6.28, 4)))
    part = np.linspace(0, 1, nu)                                      # 0 the inner edge, 1 the outer one at the knot
    verts = []
    ring_n, widest = 128, np.zeros(128)
    ring_a = 2 * math.pi * np.arange(ring_n) / ring_n
    outer = ramp01((part - 0.86) / 0.14)
    inner = ramp01((0.10 - part) / 0.10)
    for r in range(nv + 1):
        t = r / nv
        z = z_top - length * s * t
        # the cloth starts out hanging straight from the widest place above, so it has no length to crumple
        widest = np.maximum(widest, hull(outline(skin, shear, z, ring_n, 0.45)))
        rad = widest
        base = np.interp(angle % (2 * math.pi), ring_a, rad, period=2 * math.pi)
        tilt = 0.014 * s * np.cos(angle - math.radians(knot_at))      # the roll sits higher at the knot
        flare = 0.018 + 0.042 * t ** 0.88
        layer = 0.012 * ramp01((part - (1 - (2 * math.pi) / (end - begin))) / 0.1) + 0.002
        radius = base + flare + layer + lobes * 0.028 * t ** 0.55
        # the front corners are cut away, so the wrap opens over the knee
        lift = (0.17 * outer + 0.05 * inner) * t ** 1.5 * s
        verts.append(np.c_[shear[0] + radius * np.cos(angle), shear[1] + radius * np.sin(angle), z + tilt * (1 - t) + lift])
    grid = np.arange((nv + 1) * nu).reshape(-1, nu)
    quads = [(grid[r, k], grid[r + 1, k], grid[r + 1, k + 1], grid[r, k + 1]) for r in range(nv) for k in range(nu - 1)]
    mesh = bpy.data.meshes.new('sarong')
    mesh.from_pydata([tuple(v) for v in np.concatenate(verts)], [], [tuple(int(i) for i in q) for q in quads])
    obj = link(bpy.data.objects.new('sarong', mesh))
    pins = {int(i): 1.0 for i in grid[:2].ravel()}
    pins.update({int(grid[r, nu - 1 - k]): 0.9 for r in range(2, 5) for k in range(3)})
    drape = Drape(faces, posed, posed)
    drape.run(obj, pins, 4, 140, mass=0.10, bending=0.38, tension=3.4, shear=1.4, quality=12, friction=0.24)
    drape.remove()
    edges = edge_array(obj.data)
    held = coords(obj.data)
    eased = smooth_field(held.copy(), edges, len(held), 1, 0.08)
    rim = np.zeros(len(held), bool)
    rim[np.r_[grid[0], grid[-1], grid[:, 0], grid[:, -1]]] = True
    set_coords(obj.data, np.where(rim[:, None], held, eased))
    push_out(obj, skin, 0.0045)
    co = coords(obj.data)
    top = co[grid[0]]
    hem, side_a, side_b = co[grid[-1]], co[grid[:, 0]], co[grid[:, -1]]
    colour = np.ones((len(co), 4))
    colour[:, 1] = seam_distance(co, [hem, side_a, side_b]) / SEAM_M
    colour[:, 2] = 0
    paint_point(obj, colour)
    du, dv = np.linalg.norm(np.diff(co[grid], axis=1), axis=2).mean(), length * s / nv
    uv = np.c_[np.tile(np.arange(nu), nv + 1) * du + 0.1, np.repeat(np.arange(nv + 1), nu) * dv + 0.1]
    set_uv(obj, uv[np.array(quads).ravel()])
    fold_edges(obj, 0.0016, 0.009)
    obj.data.polygons.foreach_set('use_smooth', np.ones(len(obj.data.polygons), bool))
    # The roll at the waist, the knot and its two ends.
    trim = Trim()
    roll = even_line([Vector(p) for p in top], 0.009, 1, closed=False)
    seat = []
    for p in roll:
        q, n, _f, _d = skin.find_nearest(p, 0.06)
        seat.append(q + n * 0.0045 if q is not None else p)
    wobble = [0.0042 + 0.0007 * math.sin(i * 0.9) + 0.0006 * math.sin(i * 2.3 + 1) for i in range(len(seat))]
    trim.cord(seat, wobble, 8)
    a = math.radians(knot_at)
    out = Vector((math.cos(a), math.sin(a), 0.12)).normalized()
    side = Vector((-math.sin(a), math.cos(a), 0)).normalized()
    at = Vector(top[-1]) + out * 0.006
    for path, r in (([(-0.016, 0.004, 0.0), (-0.006, 0.010, 0.010), (0.008, 0.002, 0.015), (0.015, -0.010, 0.006), (0.004, -0.016, 0.002)], 0.0078),
                    ([(0.017, 0.006, 0.0), (0.004, 0.011, 0.011), (-0.009, -0.001, 0.014), (-0.013, -0.013, 0.005), (-0.002, -0.017, 0.002)], 0.0072)):
        trim.cord(spline([at + side * x + Vector((0, 0, 1)) * zz + out * o for x, zz, o in path], 18), r, 9)
    trim.leaf(at + Vector((0, 0, -0.012)) + out * 0.004 + side * 0.006, Vector((0, 0, -1)) + side * 0.45 + out * 0.25, side, out, 0.150 * s, 0.018, 0.075, 2.5, skin)
    trim.leaf(at + Vector((0, 0, -0.012)) + out * 0.008 - side * 0.006, Vector((0, 0, -1)) - side * 0.35 + out * 0.35, side, out, 0.115 * s, 0.016, 0.062, 2.0, skin)
    return [obj, trim.finish('knot')]


# ---------------------------------------------------------------- tower duty clothes (Constant Bearing)

def group_weight(body, *names):
    """Per vertex, the summed weight of the vertex groups named."""
    idx = {g.index for g in body.vertex_groups if g.name in names}
    return np.array([sum(g.weight for g in v.groups if g.group in idx) for v in body.data.vertices])


class OnSkin:
    """Garment vertices traced back to the skin: the nearest posed skin point, its normal, and where that point was at rest. `soft` is the posed body with its
    small forms (nipples, the lines of the muscles, the cleft of the seat, the toes) smoothed away, without shrinking: what a garment with some body of its own rests on."""

    def __init__(self, body, rest, posed, rounds=70):
        self.faces = [tuple(p.vertices) for p in body.data.polygons]
        self.rest, self.posed = rest, posed
        self.tree = bvh_of(posed, self.faces)
        edges = edge_array(body.data)
        count = np.zeros(len(posed))
        np.add.at(count, edges.ravel(), 1)
        co = posed.copy()
        for _ in range(rounds):
            for k in (0.5, -0.53):                       # Taubin: a step in and a step back out, so the body keeps its volume
                total = np.zeros_like(co)
                np.add.at(total, edges[:, 0], co[edges[:, 1]])
                np.add.at(total, edges[:, 1], co[edges[:, 0]])
                co = co + (total / np.maximum(count, 1)[:, None] - co) * k
        self.soft = bvh_of(co, self.faces)

    def above_soft(self, co):
        """Height over the smoothed body and its normal there."""
        h, n = np.empty(len(co)), np.empty_like(co)
        for i, p in enumerate(co):
            q, nn, _f, _d = self.soft.find_nearest(Vector(p))
            n[i] = nn
            h[i] = (Vector(p) - q).dot(nn)
        return h, n

    def trace(self, co):
        out_rest, out_q, out_n = np.empty_like(co), np.empty_like(co), np.empty_like(co)
        for i, p in enumerate(co):
            q, n, f, _d = self.tree.find_nearest(Vector(p))
            ids = list(self.faces[f])
            w = 1 / (np.linalg.norm(self.posed[ids] - np.array(q), axis=1) + 1e-5)
            out_rest[i] = (self.rest[ids] * w[:, None]).sum(0) / w.sum()
            out_q[i], out_n[i] = q, n
        return out_rest, out_q, out_n


def ease_out(obj, skin, ease, rounds=6, gap=0.002, inner=1, hold=0.55, soft=0.0):
    """Stand the cloth off the skin by `ease(rest points)` metres, then relax it so it spans hollows and creases the way woven cloth does: `rounds` times, `inner`
    smoothing steps and then no point nearer the skin than `gap` plus `hold` of its ease, nor nearer the smoothed body (`OnSkin.soft`) than `soft` of its ease.
    Many steps bridge the body's anatomy the way a jacket does."""
    co = coords(obj.data)
    at_rest, q, n = skin.trace(co)
    want = ease(at_rest)
    h = np.einsum('ij,ij->i', co - q, n)
    co = q + n * np.maximum(h, 0)[:, None] + n * want[:, None]
    edges = edge_array(obj.data)
    border = np.zeros(len(co), bool)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    for e in bm.edges:
        if e.is_boundary:
            border[[v.index for v in e.verts]] = True
    bm.free()
    count = np.zeros(len(co))
    np.add.at(count, edges.ravel(), 1)
    for _ in range(rounds):
        for _k in range(inner):
            total = np.zeros_like(co)
            np.add.at(total, edges[:, 0], co[edges[:, 1]])
            np.add.at(total, edges[:, 1], co[edges[:, 0]])
            mean = total / np.maximum(count, 1)[:, None]
            # Only along the skin's normal: sliding across the surface would pull the cloth off knees and toes and leave long triangles through them.
            step = np.einsum('ij,ij->i', mean - co, n)[:, None] * n
            co = np.where(border[:, None], co, co + step * 0.5)
        _r, q, n = skin.trace(co)
        h = np.einsum('ij,ij->i', co - q, n)
        floor = gap + want * hold
        co = co + n * np.maximum(floor - h, 0)[:, None]
        if soft:
            hs, ns = skin.above_soft(co)
            co = co + ns * np.maximum(want * soft - hs, 0)[:, None]
    set_coords(obj.data, co)
    return at_rest


def bend_folds(co, normal, now, joints, amplitude, wavelength=0.024, reach=0.075, seed=0.0):
    """Concertina folds where a limb is bent: ridges across the limb, deepest on the inside of the bend, none where it is straight."""
    out = np.zeros(len(co))
    for a, j, c in joints:
        A, J, C = (np.array(now[k]) for k in (a, j, c))
        u, w = A - J, C - J
        cos = np.dot(u, w) / (np.linalg.norm(u) * np.linalg.norm(w))
        bend = np.clip((math.pi - math.acos(np.clip(cos, -1, 1))) / (math.pi / 2), 0, 1)
        if bend < 0.05:
            continue
        inside = u / np.linalg.norm(u) + w / np.linalg.norm(w)
        inside /= max(np.linalg.norm(inside), 1e-6)
        axis = (C - A) / np.linalg.norm(C - A)
        d = co - J
        dist = np.linalg.norm(d, axis=1)
        near = np.exp(-(dist / reach) ** 2)
        side = 0.35 + 0.65 * np.clip(np.einsum('ij,j->i', d, inside) / np.maximum(dist, 1e-6), 0, 1)
        t = d @ axis
        across = d - np.outer(t, axis)
        wobble = 0.35 * np.sin(across @ np.cross(axis, inside) * 60 + seed) + 0.25 * np.sin(across @ inside * 47 + 1.7 + seed)
        ridge = np.sin(2 * math.pi * t / wavelength + wobble * 2.2)
        out += amplitude * bend * near * side * (ridge * ridge - 0.45)
    return out


def metre_uv(obj, at_rest, regions):
    """UVs in metres from where each point was at rest: round an upright axis on the torso, round each limb's own axis elsewhere."""
    u, v = np.empty(len(at_rest)), np.empty(len(at_rest))
    for mask, origin, axis, radius in regions:
        o, a = np.array(origin), np.array(axis) / np.linalg.norm(axis)
        d = at_rest[mask] - o
        along = d @ a
        ref = np.cross(a, (1, 0, 0)) if abs(a[0]) < 0.9 else np.cross(a, (0, 1, 0))
        ref /= np.linalg.norm(ref)
        side = np.cross(a, ref)
        u[mask] = np.arctan2(d @ side, d @ ref) * radius
        v[mask] = along
    per = []
    for p in obj.data.polygons:
        ids = list(p.vertices)
        q = np.c_[u[ids], v[ids]]
        if np.ptp(q[:, 0]) > 2.0 * min(r for *_x, r in regions):
            q[q[:, 0] < 0, 0] += 2 * math.pi * max(r for *_x, r in regions)
        per.append(q)
    q = np.concatenate(per)
    q -= q.min(0) - 0.1
    q[:, 0] = np.mod(q[:, 0], 9.5)
    set_uv(obj, q)


def thread_paint(obj, seams, hems, ribs=None):
    """The garment's colour: g the distance to the nearest seam, a to the nearest hem, b the ribbed knit, over SEAM_M."""
    co = coords(obj.data)
    colour = np.ones((len(co), 4))
    colour[:, 1] = np.minimum(seams, SEAM_M) / SEAM_M
    colour[:, 2] = 0 if ribs is None else ribs
    colour[:, 3] = np.minimum(hems, SEAM_M) / SEAM_M
    paint_point(obj, colour)


def duty(human, rest, posed, joints, now, drop=0.014, collar_apart=False):
    """The tower's duty uniform: a hip-length zipped jacket with a stand collar, ribbed cuffs and a bronze shoulder patch, straight trousers and shoes.
    Every piece is the posed skin, cut and stood off by its ease, so it fits the authored pose exactly. `drop` is how much further from the body the jacket
    hangs at its hem than at the chest (a fitted bodice takes less). Returns [jacket, trousers, shoes, trim], and
    with `collar_apart` the stand collar as a fifth piece instead of joined to the jacket."""
    body, s = human.body, human.scale
    skin = OnSkin(body, rest, posed)
    rest_tree, skin_tree = bvh_of(rest, skin.faces), skin.tree
    J = {k: np.array(v) for k, v in joints.items()}
    x, y, z = rest.T
    hips, neck, chest = J['Hips'], J['Neck'], J['Spine2']
    arm = {sd: group_weight(body, f'{sd}ForeArm', f'{sd}Hand', *[f'{sd}Hand{f}{k}' for f in ('Index', 'Middle', 'Ring', 'Pinky', 'Thumb') for k in (1, 2, 3)]) for sd in ('Left', 'Right')}
    upper = {sd: group_weight(body, f'{sd}Arm', f'{sd}ForeArm', f'{sd}Hand') for sd in ('Left', 'Right')}
    legs = group_weight(body, 'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase', 'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase')
    hem_z = hips[2] - 0.085 * s

    def wrist_field(sd):
        e, w = J[f'{sd}ForeArm'], J[f'{sd}Hand']
        d = (w - e) / np.linalg.norm(w - e)
        return np.where(arm[sd] > 0.2, (rest - w) @ -d + 0.006 * s, 1.0)
    back = ramp01((y - neck[1]) / (0.06 * s) + 0.5)
    neckline = neck[2] - 0.014 * s + 0.022 * s * back
    field = smooth_min(z - hem_z, neckline - z, wrist_field('Left'), wrist_field('Right'), k=0.004)
    jacket, loops = cut('jacket', body, rest, posed, field, gap=0.003, smoothing=16, bridge=0.85)
    print(f'  jacket: {len(jacket.data.vertices)} vertices, {len(loops)} borders')

    def sleeve_t(p, sd):
        """0 at the shoulder, 1 at the wrist, along that arm at rest."""
        a, w = J[f'{sd}Arm'], J[f'{sd}Hand']
        d = w - a
        return np.clip((p - a) @ d / (d @ d), 0, 1.2)

    def jacket_ease(p):
        e = np.full(len(p), 0.016)
        for sd, sx in (('Left', 1), ('Right', -1)):
            on = (p[:, 0] * sx > 0.16 * s) | ((p[:, 0] * sx > 0.10 * s) & (p[:, 2] > J[f'{sd}Arm'][2] - 0.05 * s))
            t = sleeve_t(p, sd)
            cuff = np.clip((t - 0.93) / 0.05, 0, 1)
            e = np.where(on, 0.011 + 0.006 * np.clip(t, 0, 1) - 0.013 * cuff, e)
        low = np.clip((chest[2] - p[:, 2]) / (chest[2] - hem_z), 0, 1)            # below the chest the jacket hangs, it is not held in at the waist
        e = np.where(e > 0.0155, e + drop * low, e)
        # the neckline closes on the collar band, 8.5 mm off the neck
        neck_in = np.clip((p[:, 2] - (neck[2] - 0.07 * s)) / (0.05 * s), 0, 1)
        return e + (0.0075 - e) * neck_in
    j_rest = ease_out(jacket, skin, jacket_ease, rounds=12, inner=24, hold=0.0, gap=0.003, soft=0.7)
    # Collar: a band stood up from the neckline, round the neck.
    top = max(loops, key=lambda l: np.mean([p.z for p in l]))
    up = (now['Head'] - now['Neck']).normalized()
    ring = even_line(top, 0.005, 2)
    rows, height = 7, 0.034 * s
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new('UVMap')
    grid, run = [], [0.0]
    for p, q in zip(ring, ring[1:]):
        run.append(run[-1] + (q - p).length)
    for i, p in enumerate(ring):
        col = []
        for k in range(rows + 1):
            h = height * k / rows
            c = p + up * h
            hit, n, _f, _d = skin_tree.find_nearest(c, 0.08)
            out = 0.0085 + 0.0025 * k / rows
            col.append(bm.verts.new(hit + n * out if hit is not None else c))
        grid.append(col)
    for i in range(len(grid) - 1):
        for k in range(rows):
            f = bm.faces.new((grid[i][k], grid[i + 1][k], grid[i + 1][k + 1], grid[i][k + 1]))
            for l, (ii, kk) in zip(f.loops, ((i, k), (i + 1, k), (i + 1, k + 1), (i, k + 1))):
                l[uv_layer].uv = (0.1 + run[ii], 0.1 + height * kk / rows)
    bm.normal_update()
    axis_at = Vector(now['Neck'])
    outward = sum(((f.calc_center_median() - axis_at) - up * (f.calc_center_median() - axis_at).dot(up)).normalized().dot(f.normal) for f in bm.faces)
    if outward < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
        bm.normal_update()
    collar_mesh = bpy.data.meshes.new('collar')
    bm.to_mesh(collar_mesh)
    bm.free()
    collar = link(bpy.data.objects.new('collar', collar_mesh))
    hc = np.array([[height * k / rows for k in range(rows + 1)] for _i in grid]).ravel()
    thread_paint(collar, np.minimum(hc, height - hc) + 0.002, height - hc)
    for f in collar.data.polygons:
        f.use_smooth = True
    # The jacket's seams and hems, read where each point was at rest.
    side_y = J['Spine1'][1]
    armpit_z = min(J['LeftArm'][2], J['RightArm'][2]) - 0.08 * s
    seams = np.full(len(j_rest), SEAM_M)
    jx, jy, jz = j_rest.T
    torso = (upper['Left'] + upper['Right'])
    for sd, sx in (('Left', 1), ('Right', -1)):
        a, w = J[f'{sd}Arm'], J[f'{sd}Hand']
        d = (w - a) / np.linalg.norm(w - a)
        hole = np.abs((j_rest - (a + d * 0.035 * s)) @ d)
        seams = np.where(np.linalg.norm(j_rest - a, axis=1) < 0.16 * s, np.minimum(seams, hole), seams)
    flank = (np.abs(jx) > 0.07 * s) & (jz < armpit_z)
    seams = np.where(flank, np.minimum(seams, np.abs(jy - side_y)), seams)
    yoke = (jz > armpit_z) & (np.abs(jx) > 0.07 * s) & (np.abs(jx) < 0.17 * s)
    seams = np.where(yoke, np.minimum(seams, np.abs(jy - neck[1])), seams)
    pocket = (jy < side_y - 0.04 * s) & (np.abs(np.abs(jx) - 0.085 * s) < 0.045 * s) & (jz > chest[2] - 0.12 * s)
    seams = np.where(pocket, np.minimum(seams, np.abs(jz - (chest[2] + 0.015 * s))), seams)
    front = jy < side_y
    seams = np.where(front & (jz > hem_z), np.minimum(seams, np.abs(jx) + 0.003), seams)
    jco = coords(jacket.data)
    hems = seam_distance(jco, [[tuple(p) for p in even_line(l, 0.006, 1)] for l in loops if l is not top])
    ribs = np.zeros(len(j_rest))
    for sd, sx in (('Left', 1), ('Right', -1)):
        on = j_rest[:, 0] * sx > 0.16 * s
        ribs = np.where(on, np.clip((sleeve_t(j_rest, sd) - 0.93) / 0.01, 0, 1), ribs)
    thread_paint(jacket, seams, hems, ribs)
    metre_uv(jacket, j_rest, [(~((np.abs(j_rest[:, 0]) > 0.16 * s)), (hips[0], hips[1], 0), (0, 0, 1), 0.16),
                              (j_rest[:, 0] > 0.16 * s, J['LeftArm'], J['LeftHand'] - J['LeftArm'], 0.05),
                              (j_rest[:, 0] < -0.16 * s, J['RightArm'], J['RightHand'] - J['RightArm'], 0.05)])
    folds_at = [('LeftArm', 'LeftForeArm', 'LeftHand'), ('RightArm', 'RightForeArm', 'RightHand'), ('Spine1', 'Hips', 'LeftLeg'), ('Spine1', 'Hips', 'RightLeg')]
    # Trousers: waist under the jacket to the ankle.
    hem_t = J['LeftFoot'][2] + 0.012 * s
    trunk = np.zeros(len(rest), bool)
    trunk[np.unique(np.concatenate([np.array(f) for f in skin.faces]))] = True
    t_field = smooth_min(hips[2] + 0.035 * s - z, z - hem_t, k=0.004)
    limbs = {g.index for g in body.vertex_groups if 'Arm' in g.name or 'Hand' in g.name}
    hands = np.array([sum(g.weight for g in v.groups if g.group in limbs) for v in body.data.vertices])
    t_field[hands > 0.05] = -0.02                     # at rest the hands hang beside the thighs
    trousers, t_loops = cut('trousers', body, rest, posed, t_field, gap=0.003, smoothing=18, bridge=0.95)

    def trouser_ease(p):
        t = np.clip((hips[2] - p[:, 2]) / (hips[2] - hem_t), 0, 1)
        return 0.006 + 0.022 * t ** 1.2
    t_rest = ease_out(trousers, skin, trouser_ease, rounds=12, inner=24, hold=0.1, gap=0.003, soft=0.35)
    tx, ty, tz = t_rest.T
    t_seams = np.full(len(t_rest), SEAM_M)
    for sx, sd in ((1, 'Left'), (-1, 'Right')):
        # the side seam and the inseam: where the leg's front and back halves meet, round the leg's own line from hip to knee to ankle
        line = np.array([J[f'{sd}Foot'], J[f'{sd}Leg'], J[f'{sd}UpLeg']])
        centre_y = np.interp(tz, line[:, 2], line[:, 1])
        t_seams = np.where((tx * sx > 0.0) & (tz < hips[2] - 0.05), np.minimum(t_seams, np.abs(ty - centre_y)), t_seams)
    t_seams = np.minimum(t_seams, np.where(tz > hips[2] - 0.20 * s, np.abs(tx) + 0.002, SEAM_M))
    tco = coords(trousers.data)
    low = [l for l in t_loops if np.mean([p.z for p in l]) < np.mean([p.z for l2 in t_loops for p in l2])] or t_loops
    thread_paint(trousers, t_seams, seam_distance(tco, [[tuple(p) for p in even_line(l, 0.006, 1)] for l in low]))
    metre_uv(trousers, t_rest, [(tx >= 0, J['LeftUpLeg'], J['LeftFoot'] - J['LeftUpLeg'], 0.08), (tx < 0, J['RightUpLeg'], J['RightFoot'] - J['RightUpLeg'], 0.08)])
    folds_legs = [('LeftUpLeg', 'LeftLeg', 'LeftFoot'), ('RightUpLeg', 'RightLeg', 'RightFoot'), ('Spine1', 'LeftUpLeg', 'LeftLeg'), ('Spine1', 'RightUpLeg', 'RightLeg')]
    # Shoes: the foot below the ankle, closed over the toes.
    s_field = J['LeftFoot'][2] + 0.024 * s - z
    s_field[~(legs > 0.3)] = -0.02
    shoes, s_loops = cut('shoes', body, rest, posed, s_field, gap=0.003, smoothing=24, bridge=1.0)
    # Relaxed for long, so the upper closes over the toes the way a shoe's last does instead of following them.
    s_rest = ease_out(shoes, skin, lambda p: 0.004 + 0.006 * np.clip((J['LeftFoot'][2] - p[:, 2]) / (0.05 * s), 0, 1), rounds=30, inner=30, gap=0.0035, hold=0.5)          # resting them on the smoothed foot crumples the cloth between the toes
    thread_paint(shoes, np.full(len(s_rest), SEAM_M), seam_distance(coords(shoes.data), [[tuple(p) for p in l] for l in s_loops]))
    metre_uv(shoes, s_rest, [(s_rest[:, 0] >= 0, J['LeftFoot'], (0, -1, 0), 0.05), (s_rest[:, 0] < 0, J['RightFoot'], (0, -1, 0), 0.05)])
    for obj, at, amp in ((jacket, folds_at, 0.0042), (trousers, folds_legs, 0.0048)):
        co, nrm = coords(obj.data), vertex_normals(obj.data)
        lift = bend_folds(co, nrm, {k: v for k, v in now.items()}, at, amp, seed=1.3 if obj is jacket else 4.1)
        lift += 0.0011 * np.sin(co[:, 2] * 61 + 3 * np.sin(co[:, 0] * 37)) * np.sin(co[:, 0] * 43 + co[:, 1] * 29)
        set_coords(obj.data, co + nrm * lift[:, None])
    # Trim: the zip up the front and the collar, and the patch on the left sleeve.
    trim = Trim()
    zz = np.linspace(hem_z + 0.004, neck[2] - 0.014 * s, 90)
    line = []
    for hz in zz:
        o = Vector((0.0, hips[1] - 0.5, hz))
        hit = rest_tree.ray_cast(o, Vector((0, 1, 0)), 1.0)
        if hit[0] is not None:
            line.append(hit[0])
    zipped = [Vector(p) for p in carried([tuple(p) for p in line], rest, posed, skin.faces, rest_tree)]
    jtree = bvh_of(coords(jacket.data), polygons(jacket.data))
    path = []
    for p in zipped:
        q, n, _f, _d = jtree.find_nearest(p, 0.08)
        if q is not None:
            path.append(q + n * 0.0009)
    if len(path) > 8:
        trim.cord(even_line(path, 0.004, 2, closed=False), 0.0013, 6)
    a, w = J['LeftArm'], J['LeftHand']
    d = (w - a) / np.linalg.norm(w - a)
    centre_at = a + d * 0.11 * s
    hit = rest_tree.ray_cast(Vector(centre_at + np.array((0.3, 0, 0))), Vector((-1, 0, 0)), 0.5)
    c = np.array(hit[0]) if hit[0] is not None else centre_at
    p_field = 0.030 * s - np.linalg.norm(rest - c, axis=1)
    p_field[upper['Left'] < 0.5] = -0.02
    patch, _pl = cut('patch', body, rest, posed, p_field, gap=0.003, smoothing=4, bridge=0.0)
    ease_out(patch, skin, lambda p: np.full(len(p), 0.0145), rounds=2)
    thread_paint(patch, np.full(len(patch.data.vertices), SEAM_M), seam_distance(coords(patch.data), [[tuple(q) for q in l] for l in _pl]))
    wrap_uv(patch, (c[0], c[1]), 0.05)
    # A stiff badge moves as one piece: the build gives every point of it the same skin weights (human_build.py `rigid_pieces`).
    patch.vertex_groups.new(name=RIGID).add(list(range(len(patch.data.vertices))), 1.0, 'REPLACE')
    trim_obj = trim.finish('trim')
    for obj in (jacket, trousers, shoes, patch):
        fold_edges(obj, 0.0012, 0.012)
    if not collar_apart:
        activate(jacket, collar)
        bpy.ops.object.join()
    activate(trim_obj, patch)
    bpy.ops.object.join()
    return [jacket, trousers, shoes, trim_obj, *([collar] if collar_apart else [])]


def settle_over(obj, tree, gap, rounds=14):
    """Cloth that lies in or on what is under it is moved over it, and the cloth round it goes along, so that a chest or a hip fills the garment instead of breaking through."""
    co, edges = coords(obj.data), edge_array(obj.data)
    count = np.maximum(np.bincount(edges.ravel(), minlength=len(co)), 1)[:, None]
    for go in range(rounds):
        move = np.zeros_like(co)
        for i in range(len(co)):
            q, n, _f, _d = tree.find_nearest(Vector(co[i]), 0.03)
            if q is not None:
                h = (Vector(co[i]) - q).dot(n)
                if h < gap:
                    move[i] = np.array(n) * (gap - h)
        need = np.linalg.norm(move, axis=1)
        if need.max() < 0.0004:
            break
        spread = move.copy()
        for _ in range(40 if go < 4 else 12 if go < 9 else 3):
            total = np.zeros_like(co)
            np.add.at(total, edges[:, 0], spread[edges[:, 1]])
            np.add.at(total, edges[:, 1], spread[edges[:, 0]])
            spread = (spread + total / count) / 2 if go < rounds - 3 else np.where((need > 0.0004)[:, None], move, (spread + total / count) / 2)
        co = co + spread
    set_coords(obj.data, co)
    print(f"  {obj.name}: settled in {go + 1} rounds")


def arm_weight(body, side):
    """Each skin point's share in one arm, the hand's fingers included."""
    return group_weight(body, *(g.name for g in body.vertex_groups if g.name.startswith((f'{side}Arm', f'{side}ForeArm', f'{side}Hand'))))


def hand_weight(body):
    return group_weight(body, *(g.name for g in body.vertex_groups if g.name.startswith(('LeftHand', 'RightHand'))))


def tuck_in(obj, top):
    """The last word on the two layers at the waist: what lies under the top is inside it, however each was pushed off the skin. Seen from the middle of the waist the top comes first;
    a point that lies beyond it is brought back. A sleeve beside the waist is further out than the body of the top, so it never draws cloth out."""
    lies = np.empty(len(obj.data.vertices), np.float32)
    obj.data.attributes['under'].data.foreach_get('value', lies)
    outer = bvh_of(coords(top.data), [tuple(p.vertices) for p in top.data.polygons])
    co = coords(obj.data)
    under = np.flatnonzero(lies > 0)
    middle = co[under, :2].mean(0) if len(under) else np.zeros(2)
    for i in under:
        axis = Vector((float(middle[0]), float(middle[1]), float(co[i, 2])))
        way = Vector(co[i]) - axis
        far = way.length
        if far > 1e-4:
            hit = outer.ray_cast(axis, way / far, far + 0.004)
            if hit[0] is not None and hit[3] - 0.004 < far:
                co[i] = axis + way / far * (hit[3] - 0.004)
    set_coords(obj.data, co)
    obj.data.attributes.remove(obj.data.attributes['under'])


def finish_outfit(pieces, body, rest, posed, joints, covers):
    """An outfit of the wardrobe, laid on the person: kept off the skin, with cloth coordinates, hems and thickness."""
    faces = [tuple(p.vertices) for p in body.data.polygons]
    skin = bvh_of(posed, faces)
    tree = bvh_of(posed, [f for f in faces if not all(covers[i] for i in f)])       # the skin that is left; what is covered is gone and cannot show through
    J = {k: np.array(v) for k, v in joints.items()}
    arms = {s: arm_weight(body, s) for s in ('Left', 'Right')}
    for obj in pieces:
        settle_over(obj, tree, 0.003)
        if obj['slot'] == 1 and 'under' in obj.data.attributes:
            tuck_in(obj, next(o for o in pieces if o['slot'] == 0))
        co = coords(obj.data)
        at_rest, sleeve = np.empty_like(co), np.zeros((len(co), 2))
        for i, p in enumerate(co):                       # as OnSkin.trace, with the height over the skin kept
            q, _n, f, _d = skin.find_nearest(Vector(p))
            ids = list(faces[f])
            w = 1 / (np.linalg.norm(posed[ids] - np.array(q), axis=1) + 1e-5)
            at_rest[i] = (rest[ids] * w[:, None]).sum(0) / w.sum() + (p - np.array(q))
            sleeve[i] = [arms[s][ids].mean() for s in ('Left', 'Right')]
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        rim = [v.co.copy() for v in bm.verts if v.is_boundary]
        bm.free()
        hems = KDTree(max(1, len(rim)))
        for i, p in enumerate(rim or [Vector((9, 9, 9))]):
            hems.insert(p, i)
        hems.balance()
        obj.data.uv_layers.new(name='UVMap')
        thread_paint(obj, np.full(len(co), SEAM_M), np.array([hems.find(p)[2] for p in co]) if obj['slot'] != 2 else np.full(len(co), SEAM_M))
        x, slot = at_rest[:, 0], obj['slot']
        if slot in (0, 3):                               # top and what shows inside it
            regions = [(sleeve.max(1) <= 0.5, (J['Hips'][0], J['Hips'][1], 0), (0, 0, 1), 0.16), (sleeve[:, 0] > 0.5, J['LeftArm'], J['LeftHand'] - J['LeftArm'], 0.05), (sleeve[:, 1] > 0.5, J['RightArm'], J['RightHand'] - J['RightArm'], 0.05)]
        else:
            foot = slot == 2
            regions = [(m, J[f'{s}Foot' if foot else f'{s}UpLeg'], (0, -1, 0) if foot else J[f'{s}Foot'] - J[f'{s}UpLeg'], 0.05 if foot else 0.08) for m, s in ((x >= 0, 'Left'), (x < 0, 'Right'))]
        metre_uv(obj, at_rest, regions)                  # no hem is folded here: the garment was made with its own
    return pieces

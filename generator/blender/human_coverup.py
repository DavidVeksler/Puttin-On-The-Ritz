"""The beach guest's clothes: an open cover-up of printed voile over a bikini, a knot of the same cloth and a leather shoulder bag.

  blender -b --python blender/human_coverup.py -- <mannequin.npz>       # writes assets/human-wardrobe/cover-up.npz
The cover-up is the wardrobe's wrap dress cut open: no new solid. `cut_open` takes the front and the length away along smooth lines on the mannequin; from there it is an outfit like any
other (human_garment.py) and fits anybody. `extras` makes what goes with it on the posed person: the bikini, the knot and the bag.
Dyes: 0 cover-up and knot, 1 bikini, 2 bag, 3 tassel, 4 metal."""
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import human_cloth as cloth
import human_garment as garment
from human_lib import bvh_of, coords, copy_weights, edge_array, link, polygons, set_coords, vertex_normals

SOURCE = 'wrap-dress-teal'
WAIST, HEM = 1.045, 0.565             # metres on the mannequin (1.67 m): where the fronts meet, and the hem at the sides and the back
BAG_SIDE = -1                         # her right, as in the picture it was asked for with; 1 is her left


def ramp01(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def field(co):
    """Above 0 where the cover-up has cloth, in metres to its edge: a deep V to the waist, fronts that meet there and part again below, the corners of the hem rounded."""
    x, y, z = co.T
    up, down = np.maximum(z - WAIST - 0.035, 0), np.maximum(WAIST - 0.01 - z, 0)
    middle = 0.055 * ramp01(down / 0.30)
    half = 0.0035 + 0.090 * (1 - np.exp(-up / 0.115)) + 0.150 * (down / 0.40) ** 1.15
    front = np.where(y < -0.005, np.abs(x - middle) - half, 0.3)
    hem = HEM + 0.115 * np.exp(-np.maximum(front, 0) / 0.075) + 0.018 * ramp01(-y / 0.1)
    return np.minimum(front * 0.95, z - hem)


def clip(co, tri, value):
    """The triangles where `value` is above 0, cut along its zero line."""
    value = np.where(np.abs(value) < 2e-4, 2e-4, value)
    points, new, out = [tuple(p) for p in co], {}, []

    def between(a, b):
        key = (min(a, b), max(a, b))
        if key not in new:
            t = value[key[0]] / (value[key[0]] - value[key[1]])
            new[key] = len(points)
            points.append(tuple(co[key[0]] * (1 - t) + co[key[1]] * t))
        return new[key]
    for t in tri.tolist():
        ring = []
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            if value[a] > 0:
                ring.append(a)
            if (value[a] > 0) != (value[b] > 0):
                ring.append(between(a, b))
        out += [(ring[0], ring[k], ring[k + 1]) for k in range(1, len(ring) - 1)]
    out = np.array(out)
    used = np.unique(out)
    place = np.full(len(points), -1)
    place[used] = np.arange(len(used))
    return np.array(points)[used], place[out]


def cut_open(mannequin):
    base, file = np.load(mannequin), np.load(os.path.join(garment.WARDROBE, f'{SOURCE}.npz'))
    start = np.r_[0, np.cumsum(base['size'])]
    faces = [tuple(int(i) for i in base['faces'][a:b]) for a, b in zip(start, start[1:])]
    body = file['body'].astype(float)
    co, tri = clip(file['top_co'].astype(float), file['top_tri'], field(file['top_co'].astype(float)))
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in co]
    for t in tri:
        if len(set(t)) == 3 and not bm.faces.get([vs[i] for i in t]):
            bm.faces.new([vs[i] for i in t])
    bmesh.ops.dissolve_degenerate(bm, dist=0.0006, edges=bm.edges)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new('cover-up')
    bm.to_mesh(mesh)
    garment.crumbs(mesh)
    co, tri = coords(mesh), np.array(polygons(mesh))
    under = garment.covers(body, faces, [(co, tri)], True)
    print(f'  cover-up: {len(tri)} triangles, covers {under.mean():.0%} of the skin')
    np.savez_compressed(os.path.join(garment.WARDROBE, 'cover-up.npz'), body=body.astype(np.float32), covers=under, top_co=co.astype(np.float32), top_tri=tri.astype(np.int32))


# ---------------------------------------------------------------- on the person

def under_suit(suit, body, posed, faces):
    """Skin the bikini covers with some 10 mm to spare."""
    mesh = bpy.data.meshes.new('skin')
    mesh.from_pydata(posed.tolist(), [], faces)
    n, edges = vertex_normals(mesh), edge_array(mesh)
    tree = bvh_of(coords(suit.data), polygons(suit.data))
    under = np.array([tree.ray_cast(Vector(p) + Vector(d) * 0.0003, Vector(d), 0.012)[0] is not None for p, d in zip(posed, n)])
    for _ in range(3):
        grow = ~under
        open_ = grow.copy()
        grow[edges[:, 0]] |= open_[edges[:, 1]]
        grow[edges[:, 1]] |= open_[edges[:, 0]]
        under = ~grow
    return under


def taut(points, tree, gap, rounds=260):
    """A strap under tension from the first point to the last: it goes straight where it can and lies `gap` over what is in its way."""
    p = [Vector(q) for q in cloth.even_line(points, 0.012, 1, closed=False)]
    for _ in range(rounds):
        p = [p[0]] + [a.lerp((l + r) / 2, 0.8) for l, a, r in zip(p, p[1:], p[2:])] + [p[-1]]
        for i, q in enumerate(p[1:-1], 1):
            near, n, _f, _d = tree.find_nearest(q, 0.12)
            if near is not None and (q - near).dot(n) < gap:
                p[i] = near + n * gap
    return p


def band(trim, points, facing, width, thick):
    """A flat strap along `points` with its face towards `facing` (one per point)."""
    rows, run = [], 0.0
    for i, p in enumerate(points):
        t = (points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)]).normalized()
        n = (facing[i] - t * facing[i].dot(t)).normalized()
        side = t.cross(n)
        run += (p - points[i - 1]).length if i else 0
        w, h = width / 2, thick / 2
        ring = [(-w, h * 0.4), (-w * 0.93, h), (0, h), (w * 0.93, h), (w, h * 0.4), (w, -h * 0.4), (w * 0.93, -h), (0, -h), (-w * 0.93, -h), (-w, -h * 0.4)]
        rows.append(([trim.bm.verts.new(p + side * a + n * b) for a, b in ring], [a for a, _b in ring], run))
        for v, (a, _b) in zip(rows[-1][0], ring):
            v[trim.colour] = (1, min(1, (w - abs(a) + 0.0005) / cloth.SEAM_M), 0, 1)
    made = []
    for (r0, a0, s0), (r1, _a1, s1) in zip(rows, rows[1:]):
        for k in range(len(r0)):
            j = (k + 1) % len(r0)
            f = trim.bm.faces.new((r0[k], r1[k], r1[j], r0[j]))
            made.append(f)
            for l, uv in zip(f.loops, ((a0[k], s0), (a0[k], s1), (a0[j], s1), (a0[j], s0))):
                l[trim.uv].uv = (0.5 + uv[0], 0.2 + uv[1])
    made += [trim.bm.faces.new(rows[0][0]), trim.bm.faces.new(rows[-1][0][::-1])]
    bmesh.ops.recalc_face_normals(trim.bm, faces=made)


def block(trim, place, outline, profile, step=0.007):
    """A closed, sewn body: the outline (u, v) at each (depth, inset) of the profile, flat faces at both ends. `place(u, v, depth)`. Its points are spread evenly round it: with none along
    the straight sides, the light baked at the corners shows as a star on the face."""
    line = np.asarray(outline, float)
    shut = np.r_[line, line[:1]]
    long_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(shut, axis=0), axis=1))]
    at = np.linspace(0, long_[-1], max(28, round(long_[-1] / step)), endpoint=False)
    line = np.c_[np.interp(at, long_, shut[:, 0]), np.interp(at, long_, shut[:, 1])]
    ahead, behind = np.roll(line, -1, 0) - line, line - np.roll(line, 1, 0)
    n = ahead + behind
    n = np.c_[n[:, 1], -n[:, 0]] / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)          # out of a counter-clockwise outline
    rings = [[(q, trim.bm.verts.new(place(*q, d))) for q in line - n * inset] for d, inset in profile]
    for ring, (_d, inset) in zip(rings, profile):
        for _q, v in ring:
            v[trim.colour] = (1, min(1, (inset + 0.0008) / cloth.SEAM_M), 0, 1)
    around = np.r_[0, np.cumsum(np.linalg.norm(ahead, axis=1))]
    made = []
    for (a, (da, _i)), (b, (db, _j)) in zip(zip(rings, profile), zip(rings[1:], profile[1:])):
        for k in range(len(line)):
            j = (k + 1) % len(line)
            f = trim.bm.faces.new((a[k][1], a[j][1], b[j][1], b[k][1]))
            for l, uv in zip(f.loops, ((around[k], da), (around[k + 1], da), (around[k + 1], db), (around[k], db))):
                l[trim.uv].uv = (0.5 + uv[0], 0.5 + uv[1])
            made.append(f)
    for ring in (rings[0], rings[-1]):
        # rings of points inside the face, so that the stitching's distance to the edge is known on it
        last, middle = ring, np.mean([q for q, _v in ring], axis=0)
        depth = profile[0][0] if ring is rings[0] else profile[-1][0]
        for share in (0.985, 0.90, 0.72, 0.40):
            now = [(middle + (q - middle) * share, None) for q, _v in ring]
            now = [(q, trim.bm.verts.new(place(*q, depth))) for q, _v in now]
            for (q, v), (o, _w) in zip(now, ring):
                v[trim.colour] = (1, min(1, (np.linalg.norm(o - q) + profile[0][1]) / cloth.SEAM_M), 0, 1)
            for k in range(len(ring)):
                j = (k + 1) % len(ring)
                f = trim.bm.faces.new((last[k][1], last[j][1], now[j][1], now[k][1]))
                for l, q in zip(f.loops, (last[k][0], last[j][0], now[j][0], now[k][0])):
                    l[trim.uv].uv = (0.5 + q[0], 0.5 + q[1])
                made.append(f)
            last = now
        f = trim.bm.faces.new([v for _q, v in last])
        for l, (q, _v) in zip(f.loops, last):
            l[trim.uv].uv = (0.5 + q[0], 0.5 + q[1])
        made.append(f)
    bmesh.ops.recalc_face_normals(trim.bm, faces=made)


def ring_of(trim, middle, a, b, ra, rb, r):
    line = [middle + a * (ra * math.cos(t)) + b * (rb * math.sin(t)) for t in (2 * math.pi * k / 24 for k in range(25))]
    trim.cord(line, r, 7)


def bag(human, posed, faces, top, arm):
    """A saddle bag at the hip on a long strap over the shoulder of the same side. Returns [leather, tassel, metal]."""
    s, m = human.scale, BAG_SIDE
    limb = np.array([g.index for g in top.vertex_groups if 'Arm' in g.name or 'Hand' in g.name])
    share = np.array([sum(g.weight for g in v.groups if g.group in limb) for v in top.data.vertices])
    co = coords(top.data)
    trunk = [p for p in polygons(top.data) if share[list(p)].mean() < 0.45]
    skin_faces = [f for f in faces if arm[list(f)].mean() < 0.35]
    tree = bvh_of(np.r_[posed, co], skin_faces + [tuple(i + len(posed) for i in p) for p in trunk])
    solid_ = np.r_[posed[np.unique(np.concatenate([np.array(f) for f in skin_faces]))], co[np.unique(np.array(trunk))]]
    # Its face looks out and forward, its back rests on hip and skirt.
    out = Vector((m * 0.66, -0.75, 0)).normalized()
    right = Vector((0, 0, 1)).cross(out).normalized()
    up = Vector((0, 0, 1))
    wide, high, deep = 0.215 * s, 0.165 * s, 0.068 * s
    hip = posed[np.abs(posed[:, 2] - 0.80 * s) < 0.02 * s]
    middle = Vector((m * np.abs(hip[:, 0][arm[np.abs(posed[:, 2] - 0.80 * s) < 0.02 * s] < 0.1]).max() * 0.96, -0.035 * s, 0.745 * s))
    rel = solid_ - np.array(middle)
    near = (np.abs(rel @ np.array(right)) < wide / 2) & (np.abs(rel[:, 2]) < high / 2 + 0.01) & (rel @ np.array(out) > -0.25)
    middle += out * (max(0.0, (rel[near] @ np.array(out)).max()) + 0.004)
    lean = 0.0
    place = lambda u, v, d: middle + right * u + up * (v + lean) + out * d
    leather, tassel, metal = cloth.Trim(), cloth.Trim(), cloth.Trim()
    # Body: square shoulders, round lower corners, fuller at the bottom.
    shape = [(q[0] * (1 + 0.05 * max(0, -q[1]) / (high / 2)), q[1]) for q in cloth.rounded(wide, high, 0.028 * s, 7)]
    block(leather, place, shape, [(0, 0.007), (0.003, 0.0015), (0.010, 0), (deep * 0.5, -0.002), (deep - 0.012, 0), (deep - 0.004, 0.0015), (deep, 0.007)])
    # The flap: over the top and two thirds down the front, its lower edge a shallow curve, a lace band sewn along it.
    w, t0 = wide / 2 + 0.003, high / 2
    edge = [(w * math.cos(a), t0 - 0.052 * s + 0.058 * s * math.sin(a) * abs(math.sin(a)) ** 0.15) for a in np.linspace(math.pi, 2 * math.pi, 26)]
    flap = [*edge, (w, t0 - 0.002), (w * 0.97, t0 + 0.004), (-w * 0.97, t0 + 0.004), (-w, t0 - 0.002)]
    block(leather, lambda u, v, d: place(u, v, deep + 0.001 + d), flap, [(0, 0), (0.0032, 0), (0.0042, 0.0012)])
    block(leather, lambda u, v, d: place(u, t0 + 0.0005 + d, deep / 2 + v), cloth.rounded(2 * w, deep + 0.010, 0.006, 3), [(0, 0), (0.0036, 0), (0.0046, 0.0012)])
    for inset in (0.010, 0.0165):                                                  # a corded braid that follows the flap's edge
        middle_uv = np.array([0, t0])
        line = []
        for k, q in enumerate(edge[1:-1]):
            q = np.array(q)
            q = q + (middle_uv - q) / np.linalg.norm(middle_uv - q) * inset * s
            line.append(place(q[0], q[1], deep + 0.0060 + 0.0006 * (k % 2)))
        leather.cord(cloth.spline(line, 90), [0.0013 + 0.0006 * math.sin(k * 1.9) for k in range(len(cloth.spline(line, 90)))], 6)
    # A tab over the flap's edge with a stud, and the tassel hung from it.
    block(leather, lambda u, v, d: place(u, v - 0.012 * s, deep + 0.0055 + d), cloth.rounded(0.024 * s, 0.052 * s, 0.010 * s, 5), [(0, 0), (0.003, 0), (0.004, 0.001)])
    stud = place(0, -0.020 * s, deep + 0.0100)
    metal.cord([stud, stud + out * 0.0022, stud + out * 0.0034], [0.0062, 0.0062, 0.0040], 14)
    hang = place(-wide / 2 - 0.004, high / 2 - 0.030 * s, deep * 0.72)
    # Side lugs and D-rings, one at each end of the bag's top edge: the strap's two ends.
    ends = []
    for side in (1, -1):
        base = place(side * (wide / 2 - 0.010 * s), high / 2 - 0.004, deep / 2)
        band(leather, [base + up * h for h in (-0.030 * s, -0.012 * s, 0.006, 0.019)], [right * side] * 4, 0.021 * s, 0.0034)
        ring_of(metal, base + up * 0.026, out, up, 0.0145, 0.0095, 0.0017)
        ends.append(base + up * 0.035)
    # The strap: from the front ring up over the shoulder, close to the neck, and down the back to the other ring.
    front, back = sorted(ends, key=lambda p: p.y)
    neck, collar = human.now['Neck'], human.now['RightArm' if m < 0 else 'LeftArm']
    over = Vector((neck.x + (collar.x - neck.x) * 0.66, (neck.y + collar.y) / 2, neck.z + 0.10))
    hit = tree.ray_cast(over, Vector((0, 0, -1)), 0.3)
    over = hit[0] + Vector((0, 0, 0.004))
    chest = Vector((over.x * 1.02, over.y - 0.16, over.z - 0.16))
    blade = Vector((over.x * 1.02, over.y + 0.15, over.z - 0.16))
    line = taut([front, chest, over], tree, 0.0042)[:-1] + taut([over, blade, back], tree, 0.0042)
    line = cloth.even_line(line, 0.011, 1, closed=False)
    facing = []
    for p in line:
        q, n, _f, d = tree.find_nearest(p, 0.4)
        free = min(1.0, max(0.0, ((d if d is not None else 1) - 0.01) / 0.05))
        low = min(1.0, max(0.0, (p.z - front.z) / 0.16))
        facing.append((n * low * (1 - 0.6 * free) + Vector((m, 0, 0)) * (1 - low * (1 - 0.6 * free))).normalized())
    for _ in range(30):
        facing = [facing[0]] + [((a + b * 2 + c) / 4).normalized() for a, b, c in zip(facing, facing[1:], facing[2:])] + [facing[-1]]
    band(leather, line, facing, 0.027 * s, 0.0030)
    # The tassel: a cord, a bound head and some seventy threads.
    rng = np.random.default_rng(5)
    leather.cord([place(-wide / 2 + 0.004, high / 2 - 0.022 * s, deep * 0.72), hang, hang - up * 0.045], 0.0014, 6)
    head = hang - up * 0.045
    tassel.cord([head, head - up * 0.004, head - up * 0.012, head - up * 0.020, head - up * 0.024], [0.003, 0.0072, 0.0082, 0.0060, 0.0050], 14)
    metal.cord([head - up * (0.0215 + 0.0008 * k) for k in range(5)], [0.0050, 0.0062, 0.0064, 0.0062, 0.0050], 14)
    for k in range(76):
        a, w_ = rng.uniform(0, 2 * math.pi), math.sqrt(rng.uniform(0.05, 1))
        d = (right * math.cos(a) + out * math.sin(a)) * w_
        long_ = rng.uniform(0.074, 0.082)
        tassel.cord([head - up * 0.022 + d * 0.0046, head - up * 0.036 + d * 0.0085, head - up * (0.024 + long_ * 0.6) + d * 0.0115, head - up * (0.024 + long_) + d * (0.0125 + rng.uniform(-0.001, 0.002))], 0.00125, 4)
    made = [leather.finish('bag'), tassel.finish('tassel'), metal.finish('metal')]
    for obj, slot in zip(made, (2, 3, 4)):
        obj['slot'] = slot
        hips, chest_ = obj.vertex_groups.new(name='Hips'), obj.vertex_groups.new(name='Spine2')
        for v in obj.data.vertices:                                                # the bag goes with the hips, the strap's top with the chest
            up_ = float(ramp01((v.co.z - (middle.z + high)) / max(0.1, over.z - middle.z - high)))
            hips.add([v.index], 1 - up_, 'REPLACE')
            if up_ > 0.001:
                chest_.add([v.index], up_, 'REPLACE')
    return made


def knot(human, posed, faces, top):
    """The cover-up's own cloth tied at the waist: a small knot a hand's breadth to her left of the middle, two loops and two long ends."""
    s = human.scale
    tree = bvh_of(coords(top.data), polygons(top.data))
    waist = human.now['Hips'].lerp(human.now['Spine1'], 0.62)
    at = None
    for x in (0.088, 0.075, 0.062):
        hit = tree.ray_cast(Vector((waist.x + x * s, waist.y - 0.4, waist.z)), Vector((0, 1, 0)), 0.5)
        if hit[0] is not None:
            at, out = hit[0], hit[1]
            break
    out = Vector((out.x, out.y, 0)).normalized()
    side = Vector((0, 0, 1)).cross(out).normalized()
    up, trim = Vector((0, 0, 1)), cloth.Trim()
    at = at + out * 0.004
    for path, r in (([(-0.013, 0.004, 0.0), (-0.005, 0.008, 0.008), (0.007, 0.002, 0.012), (0.012, -0.008, 0.005), (0.003, -0.013, 0.002)], 0.0062),
                    ([(0.014, 0.005, 0.0), (0.003, 0.009, 0.009), (-0.007, -0.001, 0.011), (-0.011, -0.011, 0.004), (-0.002, -0.014, 0.002)], 0.0058)):
        trim.cord(cloth.spline([at + side * a + up * b + out * c for a, b, c in path], 18), r, 9)
    for way, length, w1 in ((0.10, 0.235, 0.036), (-0.13, 0.205, 0.034)):
        trim.leaf(at - up * 0.008 + out * 0.005 + side * way * 0.06, -up + side * way + out * 0.20, side, out, length * s, 0.012, w1, 1.5, tree)
    for way in (1, -1):                                                              # the bow's loops: a band that goes out and comes back
        loop = [at + side * way * a + up * b + out * c for a, b, c in ((0.004, 0.000, 0.006), (0.026, 0.010, 0.015), (0.050, 0.002, 0.013), (0.054, -0.012, 0.008), (0.032, -0.013, 0.006), (0.005, -0.002, 0.005))]
        line = cloth.spline(loop, 26)
        band(trim, line, [out + up * 0.9] * len(line), 0.020, 0.0012)
    obj = trim.finish('knot')
    obj['slot'] = 0
    return obj


def print_uv(top, body, rest, posed, faces, joints):
    """Metres of cloth for the print: every face lies wholly on the trunk or on one sleeve, as cut pieces do, so the pattern ends at a seam and is never drawn out across one."""
    J = {k: np.array(v) for k, v in joints.items()}
    arms = {s: cloth.arm_weight(body, s) for s in ('Left', 'Right')}
    names = {g.index: g.name for g in top.vertex_groups}
    share = {s: np.array([sum(g.weight for g in v.groups if names[g.group] in (f'{s}Arm', f'{s}ForeArm', f'{s}Hand')) for v in top.data.vertices]) for s in ('Left', 'Right')}
    owner = [max((np.mean(share[s][list(p.vertices)]), s) for s in share) for p in top.data.polygons]
    owner = np.array([s if w > 0.5 else 'Trunk' for w, s in owner])
    co, per = coords(top.data), [None] * len(top.data.polygons)
    for part in ('Trunk', 'Left', 'Right'):
        own = [] if part == 'Trunk' else [f for f in faces if arms[part][list(f)].mean() > 0.4]
        tree, mine = bvh_of(posed, own) if own else None, np.flatnonzero(owner == part)
        origin, axis, radius = (J['Hips'], np.array((0, 0, 1.0)), 0.165) if part == 'Trunk' else (J[f'{part}Arm'], J[f'{part}Hand'] - J[f'{part}Arm'], 0.055)
        axis = axis / np.linalg.norm(axis)
        ref = np.cross(axis, (1, 0, 0)) if abs(axis[0]) < 0.9 else np.cross(axis, (0, 1, 0))
        ref /= np.linalg.norm(ref)
        side, place = np.cross(axis, ref), {}
        for i in {i for k in mine for i in top.data.polygons[k].vertices}:
            if part == 'Trunk':                                                   # it hangs: below the hips it belongs to neither leg
                d = co[i] - origin
            else:
                q, _n, f, _d = tree.find_nearest(Vector(co[i]))
                ids = list(own[f])
                w = 1 / (np.linalg.norm(posed[ids] - np.array(q), axis=1) + 1e-5)
                d = (rest[ids] * w[:, None]).sum(0) / w.sum() - origin
            place[i] = math.atan2(d @ side, d @ ref) * radius, d @ axis
        for k in mine:
            q = np.array([place[i] for i in top.data.polygons[k].vertices])
            if np.ptp(q[:, 0]) > math.pi * radius:
                q[q[:, 0] < 0, 0] += 2 * math.pi * radius
            per[k] = q + {'Trunk': (2.0, 2.0), 'Left': (3.63, 2.21), 'Right': (4.87, 2.44)}[part]
    cloth.set_uv(top, np.concatenate(per))


def patches(faces):
    """Faces joined by edges, as lists."""
    left, out = set(faces), []
    while left:
        todo, one = [left.pop()], []
        while todo:
            f = todo.pop()
            one.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g in left:
                        left.discard(g)
                        todo.append(g)
        out.append(one)
    return out


def gripped(top, body, posed, faces):
    """The fronts go into the fists that hold them: cloth in or close on a hand is drawn under its skin, so no corner of it stands out between the fingers. Returns the skin of the hands."""
    hands = np.zeros(len(posed))
    index = {g.index for g in body.vertex_groups if 'Hand' in g.name}
    for v in body.data.vertices:
        hands[v.index] = sum(g.weight for g in v.groups if g.group in index)
    tree, co = bvh_of(posed, [f for f in faces if hands[list(f)].min() > 0.6]), coords(top.data)
    for i, p in enumerate(co):
        q, n, _f, d = tree.find_nearest(Vector(p), 0.03)
        if q is not None:
            h = (Vector(p) - q).dot(n)
            share = 1 - float(ramp01((h - 0.006) / 0.010)) if d < 0.016 else 0.0
            co[i] = p + (np.array(q - n * 0.005) - p) * share if h > -0.005 else p
    set_coords(top.data, co)
    return hands > 0.2


def deep(obj, posed, covered, edges, rings, least):
    """Takes away the faces that lie on covered skin, `rings` or more from its edge, in patches of `least` square metres and up: no holes in the middle of a cup. Never a crumb left over."""
    for _ in range(rings):
        open_ = ~covered
        covered = covered.copy()
        covered[edges[:, 0]] &= ~open_[edges[:, 1]]
        covered[edges[:, 1]] &= ~open_[edges[:, 0]]
    near = garment.nearest(posed, coords(obj.data), 1)[0][:, 0]
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    size = lambda some: sum(f.calc_area() for f in some)
    gone = [f for one in patches([f for f in bm.faces if all(covered[near[v.index]] for v in f.verts)]) if size(one) > least for f in one]
    bmesh.ops.delete(bm, geom=gone, context='FACES')
    bmesh.ops.delete(bm, geom=[f for one in patches(bm.faces) if size(one) < 1.5e-4 for f in one], context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    bm.to_mesh(obj.data)
    bm.free()


def extras(human, made, rest, posed, collide, joints, now):
    """What goes with the cover-up on this person. Adds to human.under the skin the bikini covers. Returns the pieces, each with its dye in `slot` and its weights."""
    human.now, body, faces = now, human.body, polygons(human.body.data)
    top = made[0]
    suit, trim = cloth.swimwear(human, rest, posed, collide, joints)
    for obj, rings, least in ((suit, 2, 4e-4), (trim, 0, 0.0)):   # what lies deep under the cover-up is not made: bows and cords would stand out through it
        deep(obj, posed, human.under, edge_array(body.data), rings, least)
    human.under = human.under | under_suit(suit, body, posed, faces)
    for obj in (suit, trim):
        cloth.settle_over(top, bvh_of(coords(obj.data), polygons(obj.data)), 0.0035)
    arm = cloth.arm_weight(body, 'Left') + cloth.arm_weight(body, 'Right')
    cloth.settle_over(top, bvh_of(posed, [f for f in faces if arm[list(f)].mean() < 0.35]), 0.003, 6)      # the hips again: what gave way to the bow must not sink into them
    print_uv(top, body, rest, posed, faces, joints)
    human.under = human.under & ~gripped(top, body, posed, faces)
    tie = knot(human, posed, faces, top)
    source = body.copy()
    source.data = body.data.copy()
    link(source)
    set_coords(source.data, posed)
    for obj in (suit, trim):
        obj['slot'] = 1
        copy_weights(obj, source)
    copy_weights(tie, top)
    bpy.data.meshes.remove(source.data)
    return [*made, tie, suit, trim, *bag(human, posed, faces, top, arm)]


if __name__ == '__main__':
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    cut_open(sys.argv[sys.argv.index('--') + 1])

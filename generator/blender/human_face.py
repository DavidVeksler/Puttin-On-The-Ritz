"""Eyes, lashes, brows, the tear line and cropped hair of the hero humans, all built on the head at rest and carried by the Head bone."""
import math
import random

import bmesh
import bpy
import numpy as np
from mathutils import Vector

from human_lib import bvh_of, coords, edge_array, link, polygons, ramp, vertex_normals

# The hairline: elevation in degrees over the head's centre for azimuths from the front (0) over the ear (90) to the nape (180).
HAIRLINE = {
    'male': ((0, 31), (20, 31), (38, 35), (50, 29), (58, 10), (66, -6), (74, -19), (80, -17), (86, -5), (96, -3), (108, -14), (118, -24), (140, -34), (180, -37)),
    'female': ((0, 30), (20, 30), (38, 27), (50, 12), (58, -1), (66, -14), (74, -22), (80, -18), (86, -6), (96, -3), (108, -13), (118, -23), (140, -34), (180, -38)),
}


def head_frame(human):
    """Centre of the skull between the ears and the head's scale against the sculpt."""
    eye = (human.eyes['L'] + human.eyes['R']) / 2
    return Vector((eye.x, eye.y + 0.088 * human.scale, eye.z + 0.012 * human.scale)), human.scale


def hairline_distance(points, human):
    """Signed distance in metres from each point to the hairline, positive inside the hair."""
    c, s = head_frame(human)
    d = np.asarray(points) - np.array(c)
    azimuth = np.degrees(np.arctan2(np.abs(d[:, 0]), -d[:, 1]))
    if human.ear_middle is not None:                     # the line drops to a sideburn and rises round the ear where this head has it
        own = np.degrees(np.arctan2(human.ear_middle[0], c.y - human.ear_middle[1]))
        own = min(max(own, 70), 118)
        azimuth = np.interp(azimuth, [0, 45, own, own + 16, 150, 180], [0, 45, 95, 118, 150, 180])          # close behind the ear it is down at the nape
    flat = np.hypot(d[:, 0], d[:, 1])
    elevation = np.degrees(np.arctan2(d[:, 2], flat))
    table = np.array(HAIRLINE[human.spec['base']], float)
    edge = np.interp(azimuth, table[:, 0], table[:, 1])
    return np.radians(elevation - edge) * np.linalg.norm(d, axis=1)


def from_bmesh(name, bm, uv=True):
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = link(bpy.data.objects.new(name, mesh))
    mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
    if uv and not mesh.uv_layers:
        mesh.uv_layers.new(name='UVMap')
    return obj


def rigid(obj, bone='Head'):
    group = obj.vertex_groups.new(name=bone)
    group.add(list(range(len(obj.data.vertices))), 1.0, 'REPLACE')
    return obj


# ---------------------------------------------------------------- eyes

def eyeballs(human):
    """The front of both eyeballs round the straight-ahead axis. The shader moves iris and cornea over them, so the balls never turn.
    UV: azimuth and angle from the axis (0 front, 1 at 110 degrees); the side is told by the sign of u in the runtime (u + 2 on the right eye)."""
    bm = bmesh.new()
    layer = bm.loops.layers.uv.new('UVMap')
    rings, sectors = 22, 36
    fill = human.spec.get('eyeCorners', 0)      # flesh in the inner corner, where the lids stand off the ball and one could look past it
    skin = coords(human.body.data) if fill else None
    for e, side in enumerate('LR'):
        c, r = human.eyes[side], human.eye_radius
        if fill:
            d = np.concatenate([skin, skin + human.closed]) - np.array(c)
            far = np.linalg.norm(d, axis=1)
            near = (far < r + 0.004) & (d[:, 1] < 0)
            lids, room = d[near] / far[near, None], far[near] - r
            nose = -1 if side == 'L' else 1

            def corner(p):
                at = math.degrees(math.acos(max(-1, min(1, -p.y))))
                inner = max(0, min(1, (nose * p.x / max(1e-6, math.hypot(p.x, p.z)) - 0.80) / 0.14)) * max(0, min(1, (at - 36) / 9)) * max(0, min(1, (100 - at) / 15))
                if not inner:
                    return 0
                # Behind the rim of the lids there is no skin: there it goes on as high as at the nearest of it, or one could look past its end.
                near_by = lids @ np.array(p)
                return fill * inner * max(0, min(0.0028, room[near_by > min(math.cos(math.radians(6)), near_by.max() - 1e-4)].min() + 0.00015))
        else:
            def corner(p): return 0
        grid = []
        for i in range(rings + 1):
            t = i / rings
            a = math.radians(110) * t
            row = []
            for k in range(sectors):
                b = 2 * math.pi * k / sectors
                p = Vector((math.sin(a) * math.cos(b), -math.cos(a), math.sin(a) * math.sin(b)))
                row.append(bm.verts.new(c + p * (r + corner(p))))
            grid.append(row)
        for i in range(rings):
            for k in range(sectors):
                k1 = (k + 1) % sectors
                f = bm.faces.new((grid[i][k], grid[i][k1], grid[i + 1][k1], grid[i + 1][k])) if i else None
                if f is None:
                    continue
                for loop, (ii, kk) in zip(f.loops, ((i, k), (i, k + 1), (i + 1, k + 1), (i + 1, k))):
                    loop[layer].uv = (kk / sectors * 0.5 + 0.5 * e, ii / rings)
        # the pole: one fan instead of a ring of coincident vertices
        pole = bm.verts.new(c + Vector((0, -r, 0)))
        for k in range(sectors):
            f = bm.faces.new((pole, grid[1][(k + 1) % sectors], grid[1][k]))
            for loop, (ii, kk) in zip(f.loops, ((0, k + 0.5), (1, k + 1), (1, k))):
                loop[layer].uv = (kk / sectors * 0.5 + 0.5 * e, ii / rings)
        for v in grid[0]:
            bm.verts.remove(v)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        side = 'L' if f.calc_center_median().x > 0 else 'R'
        if f.normal.dot(f.calc_center_median() - human.eyes[side]) < 0:
            f.normal_flip()
    return rigid(from_bmesh('eyes', bm))


def lid_margins(human):
    """The visible edge of each eye opening: in every direction round the gaze axis, the skin that comes nearest to it. (The mesh's own border lies behind the lids and
    does not move when they close.) Rows of position and closing movement, round the opening."""
    co, shut = coords(human.body.data), human.closed
    out = {}
    for side in 'LR':
        c, r = np.array(human.eyes[side]), human.eye_radius
        d = co - c
        far = np.linalg.norm(d, axis=1)
        near = np.flatnonzero((far < r + 0.0035) & (far > r * 0.97) & (d[:, 1] < -r * 0.25))
        polar = np.arccos(np.clip(-d[near, 1] / far[near], -1, 1))
        round_ = np.arctan2(d[near, 2], d[near, 0])
        rows = []
        for k in range(72):
            a = 2 * np.pi * k / 72 - np.pi
            off = np.abs((round_ - a + np.pi) % (2 * np.pi) - np.pi)
            sector = np.flatnonzero(off < 0.16)
            if not len(sector):
                continue
            i = near[sector[np.argmin(polar[sector] + off[sector] * 0.15)]]
            rows.append(np.r_[co[i], shut[i]])
        rows = np.array(rows)
        for _ in range(2):
            rows = (np.roll(rows, 1, 0) + 2 * rows + np.roll(rows, -1, 0)) / 4
        out[side] = rows
    return out


def resample(points, count):
    points = np.asarray(points)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    s = np.linspace(0, length[-1], count)
    return np.c_[[np.interp(s, length, points[:, k]) for k in range(points.shape[1])]].T


def rim_lines(human):
    """Upper and lower lid line of each eye from the inner to the outer corner: points where skin meets the eyeball, and their closing movement."""
    lines = {}
    for side, rows in lid_margins(human).items():
        sx = 1 if side == 'L' else -1
        c, r = np.array(human.eyes[side]), human.eye_radius
        d = np.linalg.norm(rows[:, :3] - c, axis=1, keepdims=True)
        rows[:, :3] = c + (rows[:, :3] - c) / d * np.clip(d, r + 0.0004, r + 0.0014)
        inner, outer = int(np.argmin(rows[:, 0] * sx)), int(np.argmax(rows[:, 0] * sx))
        ring = np.roll(rows, -inner, 0)
        k = (outer - inner) % len(rows)
        one, two = ring[:k + 1], np.r_[ring[k:], ring[:1]][::-1]
        upper, lower = (one, two) if one[:, 2].mean() > two[:, 2].mean() else (two, one)
        lines[side] = {'upper': upper, 'lower': lower}
        print(f'  lids {side}: {len(upper)} + {len(lower)} points, upper closes {np.linalg.norm(upper[:, 3:], axis=1).max() * 1000:.1f} mm')
    return lines


def ribbon(bm, layer, path, widths, across, shade):
    """A flat tapering hair along `path`; `across` is the direction of its width. Returns the new vertices in order of the path.
    The colour tells the shader which way and how far each edge lies from the middle (rgb direction, a half width over 0.2 mm), so a hair thinner than
    a pixel is drawn a pixel wide and fainter instead of as broken dots."""
    side = bm.verts.layers.float_color.get('Color') or bm.verts.layers.float_color.new('Color')
    rows = []
    for p, w in zip(path, widths):
        if w <= 0:
            rows.append((bm.verts.new(p),) * 2)
            rows[-1][0][side] = (0.5, 0.5, 0.5, 0)
        else:
            rows.append((bm.verts.new(p - across * w / 2), bm.verts.new(p + across * w / 2)))
            for v, k in zip(rows[-1], (-0.5, 0.5)):
                v[side] = (0.5 + across.x * k, 0.5 + across.y * k, 0.5 + across.z * k, min(1, w / 2 / 0.0002))
    n = len(rows) - 1
    for i, (a, b) in enumerate(zip(rows, rows[1:])):
        ring = [a[0], a[1], b[1], b[0]] if b[0] is not b[1] else [a[0], a[1], b[0]]
        f = bm.faces.new(ring)
        for loop, v in zip(f.loops, (i, i, i + 1, i + 1)):
            loop[layer].uv = (shade, v / n)
    return [v for row in rows for v in row]


def lashes(human, rng):
    """Single lashes along both lids. Returns the object and the displacement of its vertices when the eyes close."""
    bm = bmesh.new()
    layer = bm.loops.layers.uv.new('UVMap')
    moves = []
    s = human.scale
    female = human.spec['base'] == 'female'
    for side, lines in rim_lines(human).items():
        sx = 1 if side == 'L' else -1
        c = np.array(human.eyes[side])
        for lid, count, length, up in (('upper', 95, 0.0085 if female else 0.0068, 1), ('lower', 48, 0.0045 if female else 0.0038, -1)):
            line = resample(lines[lid], 220)
            for _ in range(count):
                t = min(0.985, max(0.03, rng.random()))
                row = line[int(t * 219)]
                root, shut = Vector(row[:3]), row[3:]
                out = Vector(row[:3] - c).normalized()
                side_fan = (t - 0.42) * 1.15 * sx
                grow = length * s * (0.55 + 0.45 * math.sin(math.pi * min(1, t * 0.85 + 0.12))) * rng.uniform(0.75, 1.1)
                outward = (Vector((0, -1, 0)) * 0.9 + out * 0.6 + Vector((side_fan, 0, 0))).normalized()
                curl = Vector((0, 0, up))
                path = [root + out * 0.0002]
                for k in range(1, 5):
                    f = k / 4
                    path.append(root + outward * grow * (f - 0.24 * f * f) + curl * grow * (0.05 * f + (0.62 if up > 0 else 0.4) * f * f))
                across = outward.cross(curl).normalized()
                w = 0.00013 * s * (1.0 if up > 0 else 0.75)
                made = ribbon(bm, layer, path, (w, w, w * 0.8, w * 0.5, 0), across, rng.random())
                moves += [shut] * len(set(made))
    bm.verts.ensure_lookup_table()
    obj = rigid(from_bmesh('lashes', bm))
    return obj, np.array(moves)


# Brow arcs from the eye centre, (outwards, up) in metres at the sculpt's scale, with the half height of the brow there.
BROW = {
    'male': ((-0.0185, 0.0160, 0.0040), (-0.010, 0.0186, 0.0056), (0.002, 0.0210, 0.0054), (0.013, 0.0216, 0.0044), (0.021, 0.0190, 0.0037), (0.027, 0.0158, 0.0028)),
    'female': ((-0.0165, 0.0190, 0.0028), (-0.008, 0.0218, 0.0034), (0.003, 0.0248, 0.0031), (0.013, 0.0256, 0.0025), (0.021, 0.0228, 0.0025), (0.0265, 0.0188, 0.0021)),
}


def brows(human, rng, count=900):
    """Single brow hairs lying along the arc, upright at the inner end and swept outwards to the tail."""
    bm = bmesh.new()
    layer = bm.loops.layers.uv.new('UVMap')
    tree = bvh_of(coords(human.body.data), polygons(human.body.data))
    s, soft = human.scale, human.spec.get('softBrows', 0)      # 0 to 1: thin and broken up, most at the inner end
    for side in 'LR':
        arc = np.array(human.brow_arcs[side] if human.brow_arcs else BROW[human.spec['base']])
        sx = 1 if side == 'L' else -1
        c = human.eyes[side]
        for _ in range(count):
            t = rng.random() ** 0.9
            f = t * (len(arc) - 1)
            i = min(int(f), len(arc) - 2)
            x, z, half = arc[i] * (1 - f + i) + arc[i + 1] * (f - i)
            v = rng.gauss(0, 0.5)
            # as many hairs to the area everywhere, thinning out towards the tail
            if abs(v) > 1.1 or rng.random() > half / arc[:, 2].max() * (1 - 0.75 * ramp(t, 0.6, 1.0)):
                continue
            if soft and rng.random() < soft * (0.18 + 0.62 * (1 - ramp(t, 0.0, 0.36)) + 0.22 * math.sin(37 * t + 4 * v + sx)):
                continue
            tangent = arc[i + 1] - arc[i]
            lean = math.atan2(tangent[1], tangent[0])
            # inner hairs stand, upper hairs sweep down and lower hairs sweep up towards the ridge
            angle = lean + (1.15 * (1 - t) ** 2.2) - 0.42 * v * (0.35 + t)
            angle += rng.gauss(0, 0.17)
            length = (0.0064 if human.spec['base'] == 'male' else 0.0058) * s * rng.uniform(0.7, 1.15) * (1 - 0.35 * t)
            start = Vector((c.x + sx * x * s, 0, c.z + (z + v * half) * s))
            direction = Vector((sx * math.cos(angle), 0, math.sin(angle)))
            path, normal = [], Vector((0, -1, 0))
            for k in range(4):
                g = k / 3
                p = start + direction * length * g + Vector((0, 0, -0.10 * length * g * g))
                hit = tree.ray_cast(Vector((p.x, c.y - 0.08, p.z)), Vector((0, 1, 0)), 0.15)
                if hit[0] is None:
                    break
                normal = hit[1]
                path.append(hit[0] + normal * (0.00015 + 0.0011 * math.sin(math.pi * min(1, g * 0.8))) * s)
            if len(path) < 4:
                continue
            w = 0.00013 * s * rng.uniform(0.8, 1.2)
            ribbon(bm, layer, path, (w * 0.8, w, w * 0.7, 0), normal.cross(direction).normalized(), rng.random())
    return rigid(from_bmesh('brows', bm))


def tear_line(human):
    """A thin wet strip where the lower lid meets the eye: it catches the light the way the tear film does."""
    bm = bmesh.new()
    layer = bm.loops.layers.uv.new('UVMap')
    moves = []
    for side, lines in rim_lines(human).items():
        c = Vector(human.eyes[side])
        line = resample(lines['lower'], 26)
        rows = []
        for row in line:
            p = Vector(row[:3])
            out = (p - c).normalized()
            up = (Vector((0, 0, 1)) - out * out.z).normalized()
            edge = c + out * (human.eye_radius + 0.00055)
            high = c + (edge + up * 0.0007 - c).normalized() * (human.eye_radius + 0.00008)
            rows.append((bm.verts.new(edge - up * 0.0002), bm.verts.new((edge + high) / 2 + out * 0.00016), bm.verts.new(high)))
            moves += [row[3:]] * 3
        for a, b in zip(rows, rows[1:]):
            for k in (0, 1):
                f = bm.faces.new((a[k], b[k], b[k + 1], a[k + 1]))
                for loop in f.loops:
                    loop[layer].uv = (0.5, 2.5)
    for f in bm.faces:
        f.normal_update()
        if f.normal.y > 0:
            f.normal_flip()
    return rigid(from_bmesh('tears', bm)), np.array(moves)


# ---------------------------------------------------------------- cropped hair

# Close curls: the longest hair, the shells of the four levels, and how much of the length the sides keep.
SHELLS = {'cropped': dict(length=0.0072, sides=0.30), 'coils': dict(length=0.024, sides=0.72, more=1.7)}


def cropped_shells(human, layers=15, length=0.0072, budget=1150, sides=0.30, more=1.0):
    """Closely cropped coils: the scalp repeated in thin shells. UV is the scalp in metres; the colour's red channel is the height of the shell
    (0 skin, 1 tips) and its green the hair length there, which fades out over the sides and at the hairline."""
    layers = round(layers * more)
    mesh = human.body.data
    co = coords(mesh)
    inside = hairline_distance(co, human)
    c, s = head_frame(human)
    ears = np.zeros(len(co), bool)
    for sx in (-1, 1):
        ear = np.array(c) + np.array([sx * 0.083, 0.006, -0.028]) * s
        ears |= (np.linalg.norm((co - ear) / np.array([0.020, 0.022, 0.026]), axis=1) < s) & (np.abs(co[:, 0] - c.x) > 0.0765 * s)
    if human.ears.any():                                 # a picture face knows its ears; hair grows on the skin round them
        from human_hair import without_ears
        ears = human.ears & (np.linalg.norm(co - without_ears(co, human.ears, edge_array(mesh)), axis=1) > 0.006 * s)
    keep = (inside > -0.004) & ~ears
    head = {g.index for g in human.body.vertex_groups if g.name in ('Head', 'Neck')}
    keep &= np.array([any(g.group in head and g.weight > 0.3 for g in v.groups) for v in mesh.vertices])
    ids = np.flatnonzero(keep)
    remap = {int(i): k for k, i in enumerate(ids)}
    faces = [[remap[i] for i in p.vertices] for p in mesh.polygons if all(i in remap for i in p.vertices)]
    cap = bpy.data.meshes.new('cap')
    cap.from_pydata([tuple(v) for v in co[ids]], [], faces)
    obj = link(bpy.data.objects.new('cap', cap))
    m = obj.modifiers.new('Reduce', 'DECIMATE')
    m.ratio = min(1, budget / (2 * len(faces)))
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.ops.object.modifier_apply(modifier=m.name)
    base, normal = coords(obj.data), vertex_normals(obj.data)
    tris = [tuple(p.vertices) for p in obj.data.polygons]
    bpy.data.objects.remove(obj, do_unlink=True)
    inside = hairline_distance(base, human)
    d = base - np.array(c)
    elevation = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    fade = sides + (1 - sides) * ramp(elevation, 2, 42)           # short at the sides and the nape, full on top
    edge = ramp(inside, -0.004, 0.010 + 0.9 * max(0.0, length - 0.0072))          # long curls round off towards the hairline
    least = 0.35 * min(1.0, 0.0072 / length)
    tall = length * s * fade * (least + (1 - least) * edge)
    # A flat unwrap round the crown that keeps lengths: good enough for a pattern of 1 mm coils.
    radius = np.radians(90 - elevation) * np.linalg.norm(d, axis=1)
    azimuth = np.arctan2(d[:, 1], d[:, 0])
    flat = np.c_[radius * np.cos(azimuth), radius * np.sin(azimuth)]
    verts, quads, uv, colour = [], [], [], []
    for k in range(layers):
        t = k / (layers - 1)
        offset = len(verts)
        verts += [tuple(p) for p in base + normal * (tall * t + 0.0004)[:, None]]
        quads += [tuple(i + offset for i in f) for f in tris]
        uv += [tuple(q) for q in flat]
        colour += [(t, e, f, 1) for e, f in zip(edge, fade)]
    out = bpy.data.meshes.new('hair')
    out.from_pydata(verts, [], quads)
    out.polygons.foreach_set('use_smooth', np.ones(len(out.polygons), bool))
    layer = out.uv_layers.new(name='UVMap')
    loops = np.empty(len(out.loops), int)
    out.loops.foreach_get('vertex_index', loops)
    layer.data.foreach_set('uv', (np.array(uv)[loops] + 0.5).ravel())
    attribute = out.color_attributes.new('Color', 'FLOAT_COLOR', 'POINT')
    attribute.data.foreach_set('color', np.array(colour, float).ravel())
    obj = rigid(link(bpy.data.objects.new('hair', out)))
    print(f'{human.id}: cropped hair, {layers} shells, {len(quads)} triangles')
    return obj


def fibre_rng(human):
    return random.Random(sum(ord(ch) * (i + 7) for i, ch in enumerate(human.id)))

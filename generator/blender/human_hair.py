"""Longer hair of the hero humans as strand cards.

Hair is groomed on the head at rest: guide curves start on the scalp, follow the comb away from the parting, fall with gravity (turned into the head's own frame, so the
hair of somebody who lies down falls to where down is) and are kept a layer's height off the skin. Each guide carries one card of the strand sheet
(`strands` in tools/skin.py): the dense clumps make the under layers, thin ones the surface, single hairs the flyaways and the hairline.
Vertex colour: g how thin the hair is there (1 at the outside, where light comes through), b the way from root to tip, a the place along a ponytail that moves
(0 at the tie, TAIL_END at the end of its middle line), 1 for all other hair.
"""
import json
import math
import random
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from human_lib import coords, bvh_of, edge_array, link, open_uv, polygons, ramp, vertex_normals
from human_face import hairline_distance, head_frame


TAIL_END = 0.9


def poisson(points, weights, count, gap, rng):
    """`count` indices of points no closer than `gap` to each other, drawn by weight."""
    order = sorted(range(len(points)), key=lambda i: -(rng.random() ** (1 / max(weights[i], 1e-6))))
    chosen, grid = [], {}
    for i in order:
        if weights[i] <= 0 or len(chosen) >= count:
            break
        cell = tuple((points[i] // gap).astype(int))
        near = [j for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) for j in grid.get((cell[0] + dx, cell[1] + dy, cell[2] + dz), ())]
        if all(np.linalg.norm(points[i] - points[j]) >= gap for j in near):
            chosen.append(i)
            grid.setdefault(cell, []).append(i)
    return chosen


def ragged(points, inside, s, rng, deep=0.0075):
    """How far inside the hairline each point has to lie before hair grows there: it wanders by a few millimetres round the head and thins out towards the edge root by root, so that no
    line is drawn where the hair begins."""
    waves = [(rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1), rng.uniform(0, 6.28)) for _ in range(5)]
    wander = sum(np.sin((points[:, 0] * a + points[:, 1] * b + points[:, 2] * c) / (0.011 * s) + d) for a, b, c, d in waves) / 5 ** 0.5
    alone = np.array([rng.random() for _ in range(len(points))]) ** 1.6
    return inside > (0.0015 + 0.0016 * (wander + 0.6) + deep * alone) * s


def without_ears(co, ears, edges, rings=2):
    """The skin with the ears drawn flat: their points take the mean of their neighbours until they span the rim like a membrane."""
    free = ears.copy()
    for _ in range(rings):
        grow = free.copy()
        grow[edges[:, 0]] |= free[edges[:, 1]]
        grow[edges[:, 1]] |= free[edges[:, 0]]
        free = grow
    count, out = np.bincount(edges.ravel(), minlength=len(co))[:, None], co.copy()
    for _ in range(1500):
        total = np.stack([np.bincount(edges[:, 0], out[edges[:, 1], k], len(co)) + np.bincount(edges[:, 1], out[edges[:, 0], k], len(co)) for k in range(3)], -1)
        out[free] = (total / np.maximum(count, 1))[free]
    return out


def without_skull(co, ears, faces, edges, c, rings=4):
    """The points labelled ear less the skull behind it, up to 4 cm of which the label takes in too: drawn flat with the ear it sank by 6 to 10 mm, and hair combed over it lay under the skin. The flap
    of the ear is skin with more skin close behind it, and the skull is what lies behind the flap."""
    tree, flap = bvh_of(co, faces), np.zeros(len(co), bool)
    for i in np.flatnonzero(ears):
        v = Vector(co[i])
        for lean in (0.0, 0.3, 0.8):
            way = Vector((c.x - v.x, (c.y - v.y) * lean, 0)).normalized()
            flap[i] |= tree.ray_cast(v + way * 0.0006, way, 0.045)[0] is not None
    for _ in range(rings):                       # its rim and its root, which have nothing behind them
        grow = flap.copy()
        grow[edges[:, 0]] |= flap[edges[:, 1]]
        grow[edges[:, 1]] |= flap[edges[:, 0]]
        flap = grow & ears
    return ears & (flap | (co[:, 1] < np.percentile(co[flap, 1], 85)))


class Groom:
    def __init__(self, human, rest, turn, rng, planes=(), over_ears=False, through_ears=False, clothes=0.0):
        self.held, self.forward, self.strips = False, 0, None                              # forward: the side (1 her left) whose long hair falls over the shoulder to the front
        self.h, self.rng, self.clothes = human, rng, clothes
        self.c, self.s = head_frame(human)
        self.co = rest
        mesh = human.body.data
        self.normal = vertex_normals(mesh)
        self.inside = hairline_distance(rest, human)
        self.down = (Vector((0, 0, -1)) @ turn).normalized()          # gravity in the head's rest frame
        self.planes = planes                                          # (point, normal) that hair lies on, in the same frame
        self.eye = (human.eyes['L'] + human.eyes['R']) / 2
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new('UVMap')
        self.colour = self.bm.verts.layers.float_color.new('Color')
        self.along = []
        d = (rest - np.array(self.c)) / self.s
        ear = human.ears if human.ears.any() else np.linalg.norm((np.abs(d[:, [0]]) * [1, 0, 0] + d * [0, 1, 1] - [0.090, 0.008, -0.026]) / [0.018, 0.021, 0.030], axis=1) < 1
        # Hair that covers the ears falls over a smooth form round each of them: their folds would catch and tangle it.
        self.over_ears = over_ears
        faces, self.flat = polygons(mesh), rest
        self.ear_y, self.ear_x = 0.008, 0.097
        if human.ears.any():
            # A picture face brings its own ears, and which points they are is known: the hair falls over the head as it would be without them.
            own_ears = without_skull(rest, human.ears, faces, edge_array(mesh), self.c) if through_ears else human.ears
            smooth = self.flat = without_ears(rest, own_ears, edge_array(mesh), 1 if through_ears else 2)
            self.tree = bvh_of(smooth if over_ears or through_ears else rest, faces)
            # The label takes in the skin round the ear, where hair grows: the ear is what stands off the head.
            ear = own_ears & (np.linalg.norm(rest - smooth, axis=1) > 0.007 * self.s) if not over_ears else ear
            print(f'{human.id}: {human.ears.sum()} points labelled ear, {ear.sum()} stand off the head')
            self.ear_y, self.ear_x = float(d[human.ears, 1].mean()), max(0.097, float(np.abs(d[human.ears, 0]).max()) + 0.004)
            print(f'{human.id}: ears {self.ear_x * 1000:.0f} mm out, {self.ear_y * 1000:.0f} mm behind the centre')
        else:
            self.tree = bvh_of(rest, [f for f in faces if not all(ear[i] for i in f)] if over_ears else faces)
        head = {g.index for g in human.body.vertex_groups if g.name in ('Head', 'Neck')}
        own = np.array([any(g.group in head and g.weight > 0.3 for g in v.groups) for v in mesh.vertices])
        self.ear, self.own, self.faces = ear, own, faces
        self.scalp = np.flatnonzero((self.inside > -0.001) & ~ear & own)

    def clear_of(self, p, lift):
        """The point moved out to `lift` above the skin, and the skin's normal there."""
        q, n, _f, d = self.tree.find_nearest(p, 0.12)
        if q is None:
            return p, None
        lift += self.clothes * ramp((self.c.z - p.z) / self.s, 0.135, 0.175)          # from the collar down it lies on cloth
        side = (p - q).dot(n)
        if side < lift:
            p = p + n * (lift - side) if side > -0.002 or d < 0.002 else q + n * lift
        for point, up in self.planes:
            k = (p - point).dot(up)
            if k < lift * 0.4:
                p = p + up * (lift * 0.4 - k)
        return p, n

    def past_ear(self, p):
        if not self.over_ears:
            return p
        d, side = (p - self.c) / self.s, 1 if p.x > self.c.x else -1
        rest = 1 - ((d.y - self.ear_y) / 0.050) ** 2 - (max(0.0, d.z + 0.020) / 0.060) ** 2       # below the ear it hangs straight
        if rest <= 0:
            return p
        out = 0.070 + (self.ear_x - 0.070) * rest
        return p if abs(d.x) >= out else Vector((self.c.x + side * out * self.s, p.y, p.z))

    def guide(self, root, normal, comb, lift, length, stiff=0.5, fall=0.2, wave=0.0, stop=None, curl=0.0, step=0.006):
        """A curve from the scalp. `comb(p)` gives the direction the hair was combed in at a point, whose hold fades over `stiff` of the length; `stop(p)` ends it."""
        rng = self.rng
        p = Vector(root) - Vector(normal) * 0.002
        out = [p.copy()]
        velocity = (Vector(comb(p)) * 0.9 + Vector(normal) * 0.55).normalized()
        phase, run = rng.uniform(0, 6.28), 0.0
        swing = Vector((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))).normalized()
        while run < length:
            t = run / length
            hold = max(0.0, 1 - t / stiff)
            height = (p - self.c).dot(-self.down) / self.s
            free = 0 if self.held else 1 - ramp(height, -0.035, 0.015)                # once past the widest part of the head it hangs, unless it is tied
            velocity = (velocity + Vector(comb(p)) * 0.32 * hold * (1 - free) + self.down * fall * (1 - 0.65 * hold + 2.2 * free) + swing * wave * math.sin(phase + run * 55)).normalized()
            if self.clothes:                                       # on the shoulders it is gathered to the back, not spread like a cape
                x, low = (p.x - self.c.x) / self.s, ramp((self.c.z - p.z) / self.s, 0.085, 0.140)
                ahead = self.forward * x > 0.02
                velocity = (velocity + Vector((-math.copysign(ramp(abs(x), *((0.075, 0.110) if ahead else (0.050, 0.085))), x) * 0.55, (-0.20 if ahead else 0.30) * ramp(abs(x), 0.045, 0.075), 0)) * low).normalized()
            if curl and t > 0.72:
                inward = Vector((self.c.x - p.x, self.c.y - p.y, 0)).normalized()
                velocity = (velocity + inward * curl * (t - 0.72)).normalized()
            q = p + velocity * step
            q, _n = self.clear_of(q, lift * min(1.0, 0.25 + run / 0.03))
            q = self.cling(q, lift, hold)
            on = self.past_ear(q)
            lifted, q = (on - q).length > 1e-6, self.off_face(on)
            if (q - p).length > 1e-5:
                velocity = ((q - p).normalized() + velocity * 0.35).normalized()
            if lifted and velocity.x * (p.x - self.c.x) > 0:                # the ear holds it out, it does not throw it
                velocity = Vector((0, velocity.y, velocity.z)).normalized()
            p = q
            out.append(p.copy())
            run += step
            if stop and stop(p):
                break
        return out

    def cling(self, p, lift, hold):
        """Hair lies on the skull down to the widest part of the head; below it nothing holds it."""
        level = 1 if self.held else ramp((p - self.c).dot(-self.down) / self.s, -0.03, 0.02)
        if level <= 0:
            return p
        q, n, _f, d = self.tree.find_nearest(p, 0.12)
        if q is None or d <= lift:
            return p
        return p + (q + n * lift - p) * 0.55 * level

    def off_face(self, p):
        """Hair that comes down beside the face stays beside it: nothing hangs over eyes, nose or mouth."""
        s, x = self.s, p.x - self.eye.x
        z = (p.z - self.eye.z) / s
        if z < 0.040 and p.y < self.eye.y + 0.040 * s:
            edge = (0.048 + 0.010 * ramp(-z, 0.0, 0.05) - 0.014 * ramp(z, 0.0, 0.04)) * s
            if abs(x) < edge:
                p = Vector((self.eye.x + math.copysign(abs(x) * 0.4 + edge * 0.6, x), p.y, p.z))
        return p

    def card(self, path, width, column, thin=0.0, rows=11, bend=0.25, twist=0.0, flat=False, about=None, tail=None, ends=1.0, short=False, taper=0.0):
        """A strip along the path, three vertices across so that it curves with the head. `tail`: the place along the ponytail at the root and the tip of the card; `ends`: how far it goes towards the tips, where strands end one by one; `taper`: over this many metres it widens from a point at the root."""
        path = [Vector(p) for p in path]
        for _ in range(8):
            path = [path[0], *((a + b * 2 + c) / 4 for a, b, c in zip(path, path[1:], path[2:])), path[-1]]
        length = np.r_[0, np.cumsum([(b - a).length for a, b in zip(path, path[1:])])]
        if length[-1] < 0.006:
            return
        # Short pieces at the root, long ones where it hangs: even ones were 4 cm on long hair and cut through the curve of the head, so the parting lay bare.
        bow = max(1.0, math.log(0.008 / length[-1]) / math.log(1 / rows)) if length[-1] > 0.008 else 1.0
        share = np.linspace(0, 1, rows + 1) ** bow
        at = share * length[-1]
        # The shader lets a strand begin within the first 3% of it: 2 mm on short hair, but 15 mm of bare parting on long. A long one starts further along.
        begun = 0.03 * max(0.0, 1 - 0.06 / length[-1])
        points = [Vector([float(np.interp(v, length, [p[k] for p in path])) for k in range(3)]) for v in at]
        grid, frame = [], None
        if self.strips is not None:
            self.strips += [len(self.along), rows + 1, 2 if flat else 3, int(short)]
        for i, p in enumerate(points):
            t = (points[min(i + 1, rows)] - points[max(i - 1, 0)]).normalized()
            _q, n, _f, _d = self.tree.find_nearest(p, 0.2)
            n = n or Vector((0, -1, 0))
            # away from the head, not from the neck, once the hair hangs free
            radial = (p - self.c).normalized()
            n = (n * 0.5 + radial * 0.5) if about is None else (p - about).normalized()
            n = (n - t * n.dot(t)).normalized()
            frame = n if frame is None else (frame * 0.5 + n * 0.5).normalized()
            across = t.cross(frame).normalized()
            if twist:
                a = twist * i / rows
                across, out = across * math.cos(a) + frame * math.sin(a), frame * math.cos(a) - across * math.sin(a)
            else:
                out = frame
            v = share[i]
            w = width * (0.72 + 0.28 * math.sin(math.pi * min(1, v * 1.4 + 0.15))) * (1 - 0.72 * max(0, v - 0.62) / 0.38)
            if taper:
                w *= 0.22 + 0.78 * ramp(at[i], 0.0, taper)
            row = []
            for k in ((-1, 1) if flat else (-1, 0, 1)):
                vert = self.bm.verts.new(p + across * w * 0.5 * k + out * (w * bend * (0.5 if k == 0 else -0.25)))
                begins = (0.06 + 0.24 * v + 0.70 * max(0.0, v - 0.8) / 0.2) if short else (begun + (1 - begun) * v) * ends       # `short`: a hair among long ones keeps the root's colour nearly to its end
                vert[self.colour] = (1, thin, begins, 1 if tail is None else tail[0] + (tail[1] - tail[0]) * v)
                self.along.append(tuple(t))
                row.append(vert)
            grid.append(row)
        for i, (a, b) in enumerate(zip(grid, grid[1:])):
            for k in range(len(a) - 1):
                f = self.bm.faces.new((a[k], a[k + 1], b[k + 1], b[k]))
                for loop, (kk, ii) in zip(f.loops, ((k, i), (k + 1, i), (k + 1, i + 1), (k, i + 1))):
                    # 6 texels are left free on both sides of a clump
                    loop[self.uv].uv = ((column + 0.04 + 0.92 * kk / (len(a) - 1)) / 8, 1 - share[ii] * 0.985 - 0.005)

    def finish(self):
        """The mesh; one that is tied says so to the light bake (human_build.py `light`)."""
        mesh = bpy.data.meshes.new('hair')
        self.bm.normal_update()
        self.bm.to_mesh(mesh)
        self.bm.free()
        mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
        obj = link(bpy.data.objects.new('hair', mesh))
        # the way the strands run, for the highlight; smooth over the card where the faces are not
        mesh.uv_layers.new(name='Open', do_init=False)          # the order is the shader's: uv1 open direction, uv2 strand
        open_uv(obj, np.array(self.along), 'Strand')
        if self.held:
            obj['tied'] = True
        if self.strips:                                         # where each card's points are, for human_build.py `fewer_cards`
            obj['strips'] = self.strips
        head = obj.vertex_groups.new(name='Head')
        # what hangs below the collar stays with the back while the head turns
        below = ramp((self.c.z - coords(mesh)[:, 2]) / self.s, 0.12, 0.24) * (0.85 if self.clothes else 0)
        head.add(np.flatnonzero(below <= 0).tolist(), 1.0, 'REPLACE')
        if (below > 0).any():
            back = obj.vertex_groups.new(name='Spine2')
            for i in np.flatnonzero(below > 0):
                head.add([int(i)], float(1 - below[i]), 'REPLACE')
                back.add([int(i)], float(below[i]), 'REPLACE')
        print(f'{self.h.id}: hair, {sum(len(p.vertices) - 2 for p in mesh.polygons)} triangles')
        return obj


def fall(human, rest, turn, rng, _seat=None, parting=0.022, drop=0.112, rise=0.016, reach=0.30, curl=1.1, wave=0.03, clothes=0.0,
         ringlet=None, forward=0, billow=None, ends=0.0035):
    """Hair that falls from a parting to one line: a bob to the jaw unless told otherwise. `parting` metres to her left, the line `drop` below the eyes and `rise` higher at the
    nape; `reach` is the longest hair, `curl` turns the ends in. The front locks are swept off the face and tucked beside it. `ringlet` (radius, turn length, metres) winds each lock
    into a corkscrew once it has left the head. `billow` (depth, length of one, metres) lays broad waves through it that neighbouring locks share; `ends` is how uneven the cut line is."""
    g = Groom(human, rest, turn, rng, over_ears=True, clothes=clothes)
    g.forward = forward
    g.strips = [] if billow else None
    s, c, eye = g.s, g.c, g.eye
    part = c.x + parting * s
    points = g.co[g.scalp]
    inside = g.inside[g.scalp]

    def comb(p):
        d = p - c
        if d.y > 0.030 * s:       # behind the crown there is no parting: back and down, spreading a little
            return Vector((0.35 * max(-1, min(1, d.x / (0.07 * s))), 0.55 if d.z > 0.04 * s else 0.15, -0.65)).normalized()
        side = 1 if p.x > part else -1
        front = ramp(-d.y / s, 0.02, 0.075)
        # from the parting sideways; at the front also back over the temple; behind the crown straight down and back
        back = 0.30 + 0.35 * front if d.z > 0.03 * s else 0.1
        return Vector((side * 0.95, back, -0.15)).normalized()

    def line(p):
        """The height where the cut lies: jaw level beside the face, rising a little to the nape."""
        rear = ramp((p.y - eye.y) / s, 0.03, 0.15)
        return eye.z - (drop - rise * rear) * s
    cut, rows = {}, 40 if ringlet else 18 if reach < 0.4 else 20 if reach < 0.6 else 28

    def wound(path):
        """The same curve as a corkscrew: it grows from the eyes down, and locks start their turns apart from one another."""
        if billow:
            depth, long_ = (v * s for v in billow)
            own, much, waved, run, last = rng.gauss(0, 0.45), rng.uniform(0.7, 1.25), [], 0.0, path[0]
            for p in path:
                run, last = run + (p - last).length, p
                away = Vector((p.x - c.x, p.y - c.y, 0))
                out_, low = away.normalized() if away.length > 1e-6 else Vector((0, 1, 0)), (eye.z + 0.030 * s - p.z) / s
                angle = 2 * math.pi * (low * s) / long_ + 1.7 * math.atan2(away.x, away.y) + own
                # A lock that starts low lies under the others at its root, and none goes further out than its neighbours: else its blunt start shows. Never into the neck.
                grow = depth * ramp(low, 0.0, 0.13) * ramp(run / s, 0.0, 0.07)
                waved.append(p + Vector((-out_.y, out_.x, 0)) * math.sin(angle) * grow * much + out_ * (1.15 + math.cos(angle)) * 0.55 * grow)
            path = waved
        if not ringlet:
            return path
        radius, turn_ = (v * s for v in ringlet)
        phase, hand, out, run = rng.uniform(0, 6.28), rng.choice((-1, 1)), [path[0]], 0.0
        whole = max(1e-6, sum((b - a).length for a, b in zip(path, path[1:])))
        for a, b in zip(path, path[1:]):
            step = (b - a).length
            run += step
            along = (b - a) / max(step, 1e-9)
            side = along.cross(Vector((b.x - c.x, b.y - c.y, 1e-4))).normalized()
            angle = phase + hand * run / turn_ * 2 * math.pi
            grow = radius * ramp((eye.z + 0.05 * s - b.z) / s, 0.0, 0.08) * (1 - 0.62 * ramp(run / whole, 0.62, 1.0))       # a lock tapers
            fan = Vector((b.x - c.x, max(0.0, b.y - c.y), 0)) * 0.05 * ramp((eye.z - b.z) / s, 0.02, 0.16)
            out.append(b + fan + (side * math.cos(angle) + along.cross(side) * math.sin(angle)) * grow)
        return out

    def stop(p):
        return p.z < line(p) + cut['off']
    crown = ramp((points[:, 2] - c.z) / s, -0.02, 0.07)
    made = 0
    for lift, count, gap, width, columns, low, thin in ((0.0030, 260, 0.0080, 0.019, (0, 1, 2), 0.0, 0.0), (0.0065, 210, 0.0088, 0.016, (1, 2, 3), 0.02, 0.15), (0.0095, 210, 0.0085, 0.013, (2, 3, 4), 0.040, 0.5),
                                                        (0.0115, 120, 0.0095, 0.010, (4, 5), 0.045, 0.9)):
        # under layers start anywhere, the surface grows from the upper head
        if not ringlet:
            count, gap = int(count * 1.18), gap * 0.90
        weight = (inside > 0.002 if low == 0 else ragged(points, inside, s, rng, 0.005)) * (1.0 if low == 0 else ramp((points[:, 2] - c.z) / s, low - 0.05, low + 0.02) + 0.02)
        for i in poisson(points, weight, count, gap * s, rng):
            cut['off'] = rng.gauss(0, ends) * s + (0.006 * s if lift < 0.005 else 0)
            path = g.guide(points[i], g.normal[g.scalp[i]], comb, lift * s * rng.uniform(0.85, 1.2) * (2.2 if ringlet else 1.0), reach * s * (rng.uniform(0.82, 1.1) if ringlet else 1.0), stiff=0.40, fall=0.34, wave=wave, stop=stop, curl=curl)
            g.card(wound(path), width * s * rng.uniform(0.82, 1.12) * (0.85 if ringlet else 0.90), rng.choice(columns), thin, rows=rows, flat=False, twist=rng.gauss(0, 0.22))
            made += 1
    # The parting and the hairline: short fine hairs that hide where cards begin.
    # Two rows of cards start on the parting itself, so it is a line and not a gap.
    seam = np.flatnonzero((np.abs(points[:, 0] - part) < 0.0045 * s) & (points[:, 1] < c.y + 0.034 * s) & (points[:, 2] > c.z + 0.04 * s) & (inside > 0.002))
    weight = np.zeros(len(points))
    weight[seam] = 1
    for lift, count in ((0.0035, 90), (0.0065, 90), (0.0090, 80)):
        for i in poisson(points, weight, count, 0.0035 * s, rng):
            cut['off'] = rng.gauss(0, 0.004) * s
            side = rng.choice((-1, 1))
            on, up, _f, _d = g.tree.find_nearest(Vector((part + side * 0.0012 * s, points[i][1], points[i][2])))
            path = g.guide(on, up, lambda p, k=side: Vector((k * 0.95, 0.35, -0.1)).normalized() if abs(p.x - part) < 0.02 * s else comb(p), lift * s, reach * s, stiff=0.40, fall=0.34, wave=wave, stop=stop, curl=curl)
            g.card(wound(path), 0.014 * s * rng.uniform(0.8, 1.2), rng.choice((2, 3, 4)), 0.4, rows=rows, twist=rng.gauss(0, 0.1))
    # The whorl behind the parting.
    whorl = np.where(np.linalg.norm(points - np.array([part, c.y + 0.034 * s, points[:, 2].max()]), axis=1) < 0.026 * s, 1.0, 0.0)
    for i in poisson(points, whorl, 70, 0.0055 * s, rng):
        cut['off'] = rng.gauss(0, 0.004) * s
        path = g.guide(points[i], g.normal[g.scalp[i]], comb, rng.uniform(0.004, 0.010) * s, reach * s, stiff=0.4, fall=0.34, wave=wave, stop=stop, curl=curl)
        g.card(wound(path), 0.015 * s, rng.choice((2, 3, 4)), 0.4, rows=rows)
    # Behind it the hair runs apart to both sides: grow more wherever scalp is left, from just above the bare spot.
    ground = KDTree(len(points))
    for i, p in enumerate(points):
        ground.insert(p, i)
    ground.balance()
    behind = np.flatnonzero((inside > 0.006) & (points[:, 1] > c.y + 0.026 * s) & (points[:, 2] > c.z + 0.02 * s))
    for go in range(4):
        cards = BVHTree.FromBMesh(g.bm)
        for i in behind:
            n = Vector(g.normal[g.scalp[i]])
            if cards.ray_cast(Vector(points[i]) + n * 0.0003, n, 0.05)[0] is None:
                j = ground.find(Vector(points[i]) + Vector((0, -0.006, 0.006)) * s)[1]
                cut['off'] = rng.gauss(0, 0.004) * s
                path = g.guide(points[j], g.normal[g.scalp[j]], comb, (0.004 + 0.0015 * go) * s, reach * s, stiff=0.4, fall=0.34, wave=wave, stop=stop, curl=curl)
                g.card(wound(path), 0.015 * s, rng.choice((1, 2, 3)), 0.3, rows=rows)
    # Fine short hairs hide the parting and the crown: long cards leave a line of scalp there, and the shader fades their roots.
    # Curls keep their own ringlets: short cards across them read as a lattice.
    if len(seam) and not ringlet:
        front, back, top = points[seam][:, 1].min() + 0.014 * s, c.y + 0.036 * s, points[:, 2].max() + 0.02 * s
        for k in range(620 if billow else 420):
            along, side = k < (380 if billow else 280), 1 if k % 2 else -1
            if along:
                spot = Vector((part + side * rng.uniform(0.0008, 0.0020) * s, rng.uniform(front, back), top))
            else:
                angle, away = rng.uniform(0, 2 * math.pi), 0.036 * s * math.sqrt(rng.uniform(0, 1))
                spot = Vector((part + away * math.cos(angle), c.y + 0.040 * s + away * math.sin(angle), top))
            on, up, _f, _d = g.tree.ray_cast(spot, Vector((0, 0, -1)))
            if on is None:
                continue
            # Along the parting they stay on the line for the first stretch, then fall with the rest: else both sides leave the scalp bare.
            path = g.guide(on, up, lambda p, k=side, stay=along: Vector((k * 0.18, 0.92, -0.08)).normalized() if stay and abs(p.x - part) < 0.012 * s else (Vector((k * 0.95, 0.42, -0.1)).normalized() if p.y < c.y + 0.034 * s else comb(p)),
                           (rng.uniform(0.0045, 0.0075) if along else rng.uniform(0.0100, 0.0135)) * s, (rng.uniform(0.028, 0.062) if along else rng.uniform(0.05, 0.10)) * s, stiff=0.85, fall=0.18, wave=0.02)
            g.card(path, (0.0075 if along else 0.0050) * s * rng.uniform(0.7, 1.3), rng.choice((3, 4, 5)), 0.45, rows=6, twist=rng.gauss(0, 0.05), short=True)
    edge = np.abs(points[:, 0] - part) < 0.006 * s
    start = np.where((inside < 0.010) & (inside > -0.001) | edge & (points[:, 2] > c.z + 0.05 * s), 1.0, 0.0)
    for i in poisson(points, start, 240, 0.0045 * s, rng):
        path = g.guide(points[i], g.normal[g.scalp[i]], comb, 0.0022 * s, rng.uniform(0.03, 0.065) * s, stiff=0.9, fall=0.12, wave=0.05)
        g.card(path, 0.008 * s * rng.uniform(0.8, 1.3), rng.choice((5, 5, 6)), 0.8, rows=4)
    # Flyaways: single hairs that stand off the surface and leave the cut line.
    for i in poisson(points, crown, 0 if ringlet else 130, 0.010 * s, rng):      # a single straight-grown hair sticks out of a head of curls
        cut['off'] = rng.gauss(-0.002, 0.012) * s
        path = g.guide(points[i], g.normal[g.scalp[i]], comb, rng.uniform(0.010, 0.014) * s, reach * s, stiff=0.5, fall=0.28, wave=wave * 2, stop=stop, curl=rng.uniform(-0.5, 1.2))
        g.card(wound(path), 0.012 * s, rng.choice((6, 7, 7)), 1.0, rows=rows if ringlet else 9, twist=rng.gauss(0, 0.6))
    return g.finish()


def spread(human, rest, turn, rng, seat=None):
    """Hair to the shoulder blades on somebody who lies back: it leaves the forehead for the crown, falls to the sling and lies fanned out on it."""
    g = Groom(human, rest, turn, rng, planes=seat or ())
    s, c = g.s, g.c
    points = g.co[g.scalp]
    inside = g.inside[g.scalp]

    def comb(p):
        d = p - c
        return Vector((0.55 * max(-1, min(1, d.x / (0.07 * s))), 0.75, 0.15 if d.y < 0 else -0.1)).normalized()
    crown = ramp((points[:, 2] - c.z) / s, -0.03, 0.06)
    for lift, count, gap, width, columns, length, thin in ((0.0035, 220, 0.0085, 0.021, (0, 1, 2), 0.20, 0.0), (0.0075, 190, 0.0095, 0.020, (1, 2, 3), 0.24, 0.15), (0.0110, 160, 0.0100, 0.017, (2, 3, 4), 0.26, 0.5),
                                                          (0.0135, 80, 0.012, 0.013, (4, 5), 0.27, 0.9)):
        weight = (inside > 0.002) * (1.0 if lift < 0.005 else 0.15 + crown)
        count, gap = int(count * 1.16), gap * 0.90
        for i in poisson(points, weight, count, gap * s, rng):
            path = g.guide(points[i], g.normal[g.scalp[i]], comb, lift * s * rng.uniform(0.85, 1.2), length * s * rng.uniform(0.75, 1.1), stiff=0.5, fall=0.34, wave=0.09)
            g.card(path, width * s * rng.uniform(0.82, 1.15) * 0.90, rng.choice(columns), thin, flat=False, twist=rng.gauss(0, 0.28))
    # The hairline: a close row that sweeps back over the roots of the next, and loose short hairs in front of it.
    front = np.where((inside < 0.007) & (inside > -0.001), 1.0, 0.0)
    for i in poisson(points, front, 170, 0.0055 * s, rng):
        path = g.guide(points[i], g.normal[g.scalp[i]], comb, rng.uniform(0.003, 0.006) * s, rng.uniform(0.12, 0.2) * s, stiff=0.6, fall=0.3, wave=0.05)
        g.card(path, 0.013 * s * rng.uniform(0.8, 1.2), rng.choice((3, 4, 4)), 0.6, twist=rng.gauss(0, 0.15))
    start = np.where((inside < 0.010) & (inside > -0.003), 1.0, 0.0)
    for i in poisson(points, start, 260, 0.004 * s, rng):
        path = g.guide(points[i], g.normal[g.scalp[i]], comb, 0.0022 * s, rng.uniform(0.03, 0.06) * s, stiff=0.9, fall=0.12, wave=0.06)
        g.card(path, 0.008 * s * rng.uniform(0.8, 1.3), rng.choice((5, 5, 6)), 0.8, rows=4)
    for i in poisson(points, crown, 70, 0.011 * s, rng):
        path = g.guide(points[i], g.normal[g.scalp[i]], comb, rng.uniform(0.011, 0.015) * s, rng.uniform(0.18, 0.30) * s, stiff=0.6, fall=0.28, wave=0.07)
        g.card(path, 0.011 * s, rng.choice((6, 7, 7)), 1.0, rows=11, twist=rng.gauss(0, 0.4))
    return g.finish()


WHORL = (0.010, 0.056)                                            # from the head's middle, as in WAYS


def whorled(d, crown, front):
    """Hair combed to the front does not part along a line at the crown: it runs out from one point, forward before it and down behind it. (Turned like a real
    whorl, it went back beside hair that went forward, and a slit opened between them.)"""
    out = Vector((d.x - WHORL[0], d.y - WHORL[1], 0))
    far = out.length
    out = out / max(far, 1e-6)
    ahead = float(ramp(-out.y, -0.10, 1.0)) * float(ramp(far, 0.004, 0.030))
    return out * (1 - ahead) + front * ahead + Vector((0, 0, -0.55 * crown * (1 - ahead)))


def across(d, crown):
    """Combed to both sides of a parting. At the forehead the parting closes: there the hair on it goes straight back, else both sides leave a bare notch."""
    left = d.x > 0.034
    way = Vector(((0.85 if left else -0.95) * (1 - 0.6 * crown) - (0.25 if left and crown < 0.5 else 0.0), 0.30 + 0.2 * crown, -0.10 - 0.6 * crown))
    return way.lerp(Vector((0, 1, 0.15)), ramp(-d.y, 0.040, 0.064) * (1 - ramp(abs(d.x - 0.034), 0.006, 0.024)))


WAYS = {
    # where the hair on top is combed at a point `d` from the head's middle (metres at the sculpt's scale), `crown` 1 behind the whorl; x is the person's left, y the back
    'back': lambda d, crown: Vector((0.30 - 0.5 * d.x / 0.08 * crown, 0.95 - 0.45 * crown, 0.10 - 0.85 * crown)),
    'forward': lambda d, crown: whorled(d, crown, Vector((3.0 * d.x, -0.95, -0.75 * ramp(-d.y, 0.055, 0.085)))),
    'across': lambda d, crown: across(d, crown),
    'diagonal': lambda d, crown: whorled(d, crown, Vector((-0.75, -0.60, -0.80 * ramp(-d.y, 0.060, 0.085)))),
}


def crop(human, rest, turn, rng, _seat=None, side=0.017, top=0.056, way='back', stand=1.0, beside=0.0, dense=1.0, wave=0.05):
    """A short straight cut, the ears free: `top` metres long on top and `side` over the ears and the nape, where it lies down. `way` is how the top is combed (WAYS), `stand`
    how far it stands off the head, `beside` how much of the sides is combed back instead of down, `dense` more cards for shorter hair."""
    g = Groom(human, rest, turn, rng)
    s, c = g.s, g.c
    points, inside = g.co[g.scalp], g.inside[g.scalp]
    up = (points[:, 2] - c.z) / s
    forward = -(points[:, 1] - c.y) / s
    # 0 on the sides and the nape, 1 on top; over the forehead the long hair reaches down to the hairline
    upper = np.maximum(ramp(up, 0.034, 0.094), ramp(up, 0.030, 0.052) * ramp(forward, 0.050, 0.072))
    near = np.full(len(points), 1.0)
    if human.ears.any():
        rim = g.co[g.ear]
        near = np.array([np.linalg.norm(rim - p, axis=1).min() for p in points]) / s

    def comb(p):
        d = (p - c) / s
        over = max(ramp(d.z, 0.040, 0.080), ramp(d.z, 0.030, 0.050) * ramp(-d.y, 0.050, 0.072))
        crown = ramp(d.y, 0.030, 0.075)                             # behind the whorl it falls
        flat = WAYS[way](d, crown)
        down = Vector((0, 0.42 + 1.6 * beside if d.y < 0.03 else 0.10 + 0.5 * beside, -1.0 + 0.5 * beside))
        if human.ears.any() and over < 1:                          # round the ear, not into it
            away = np.array(p) - rim[np.argmin(((rim - np.array(p)) ** 2).sum(1))]
            close = ramp(0.014 * s - np.linalg.norm(away), 0, 0.010 * s)
            down = down + Vector((0, 0.9, 0.55 if d.y < g.ear_y + 0.02 else 0.0)) * float(close)
        return (down * (1 - over) + flat * over).normalized()

    def grow(i, layer, width, columns, thin, rows, jitter=1.0):
        t, edge = upper[i], ramp(inside[i], 0.0, 0.022)
        length = (side + (top - side) * t) * (0.62 + 0.38 * edge) * rng.uniform(1 - 0.18 * jitter, 1 + 0.12 * jitter)
        length = min(length, max(0.0115, near[i] * 0.9 + 0.5 * beside * side)) if t < 0.3 else length                # nothing lies far over the ear; a shorter card is not drawn
        front = ramp(-(points[i][1] - c.y) / s, 0.035, 0.075) * t
        lift = (0.0013 + 0.0013 * layer + stand * t * t * (0.0010 + 0.0032 * layer + 0.0035 * front)) * (0.5 + 0.5 * edge) * rng.uniform(0.85, 1.2)
        path = g.guide(points[i], g.normal[g.scalp[i]], comb, lift * s, length * s, stiff=1.6, fall=0.05, wave=wave, step=0.0035)
        g.card(path, width * s * rng.uniform(0.85, 1.2), rng.choice(columns), thin, rows=rows, flat=layer == 0, twist=rng.gauss(0, 0.16))
    inner = ragged(points, inside, s, rng) * 1.0
    # the sides and the nape: many short cards in three layers; the top: fewer and longer, in four
    for layer, count, gap, columns, thin in ((0, 620, 0.0058, (2, 3), 0.0), (1, 700, 0.0054, (4, 5), 0.3), (2, 700, 0.0054, (5, 6), 0.6)):
        for i in poisson(points, inner * (1 - upper) + 1e-9 * (inner > 0), count, gap * s, rng):
            grow(i, layer, (0.0100, 0.0085, 0.0085)[layer], columns, thin, 4)
    for layer, count, gap, columns, thin in ((0, 240, 0.0066, (1, 2), 0.0), (1, 240, 0.0066, (2, 3), 0.15), (2, 260, 0.0062, (3, 4, 5), 0.4), (3, 200, 0.0070, (4, 5, 5), 0.8)):
        for i in poisson(points, inner * upper, round(count * dense), gap * s / dense ** 0.5, rng):
            grow(i, layer, 0.0135, columns, thin, 8)
    # Where the top is combed two ways (a parting, the whorl), close rows start on the line itself: else the scalp shows between them.
    seam = {'across': np.abs((points[:, 0] - c.x) / s - 0.034), **{w: np.hypot((points[:, 0] - c.x) / s - WHORL[0], -forward - WHORL[1]) for w in ('forward', 'diagonal')}}.get(way)
    if seam is not None:
        spot = way in ('forward', 'diagonal')
        for layer, reach_ in ((0.3, 0.0035), (1.0, 0.0045), (1.8, 0.0070), (2.6, 0.0100)):
            for i in poisson(points, inner * (upper > 0.05) * (seam < reach_ * (3 if spot else 1)), 60 if spot else 130, 0.0032 * s, rng):
                grow(i, layer, 0.0135, (1, 2, 3), 0.2, 8)
    # Where the hair runs apart, at a whorl or a parting, scalp is left: look for it and grow hair there, from just before the bare spot.
    ground = KDTree(len(points))
    for i, p in enumerate(points):
        ground.insert(p, i)
    ground.balance()
    for go in range(4):
        cards = BVHTree.FromBMesh(g.bm)
        bare = [i for i in np.flatnonzero((inside > 0.006) & (upper > 0.05)) if cards.ray_cast(Vector(points[i]) - Vector(g.normal[g.scalp[i]]) * 0.001, Vector(g.normal[g.scalp[i]]), 0.05)[0] is None]
        for i in bare:
            way_ = comb(Vector(points[i]))
            j = ground.find(Vector(points[i]) - way_ * 0.007 * s)[1]
            grow(j if way_.dot(comb(Vector(points[j]))) > 0.3 else i, 0.6 + 0.5 * go, 0.0135, (1, 2, 3), 0.2, 6)
    # The hairline: a thin row of fine hairs, so that it neither begins like a wig nor shows the ends of cards.
    for i in poisson(points, np.where((inside < 0.010) & (inside > -0.001), 0.25 + ramp(inside, 0.0, 0.006), 0.0), 760, 0.0027 * s, rng):
        grow(i, 0.6, 0.0064, (5, 6, 6), 0.8 + 0.2 * (inside[i] < 0.003), 4, 1.6)
    for i in poisson(points, inner * (0.25 + upper), 90, 0.011 * s, rng):
        grow(i, 3.4, 0.010, (6, 7, 7), 1.0, 6, 2.0)
    return g.finish()


def tied(human, rest, turn, rng, _seat=None, knot=(0.0, 0.088, 0.012), tail=0.0, ball=0.030, clothes=0.0, guides=False):
    """Hair drawn back over the head to a knot (`knot`, from the head's middle at the sculpt's scale): a bun of radius `ball`, a tail of `tail` metres, or with `guides` the tail and loose
    strands of assets/human-strands/<id>-groom.json, which the strand hair of the same person is drawn from."""
    g = Groom(human, rest, turn, rng, through_ears=True, clothes=clothes)
    if human.id == "lifeguard":
        knot, ball = (0.0, 0.078, 0.047), 0.038
    g.held = True                                                  # up the nape too it lies on the head, all the way to the knot
    s, c = g.s, g.c
    points, inside, normal = g.co[g.scalp], g.inside[g.scalp], g.normal[g.scalp]
    # The band along the hairline, from many more points than the skin has: with a root every 6 mm the line is a row of teeth.
    may = g.own & (g.inside > -0.012) & (g.inside < 0.030)
    may[g.ear] = False
    corners = np.array([t for f in g.faces for t in ((f[0], f[k], f[k + 1]) for k in range(1, len(f) - 1)) if all(may[i] for i in t)])
    a, b = (np.array([[rng.random() for _ in range(24)] for _ in corners]) for _ in range(2))
    a, b = np.where(a + b > 1, 1 - a, a)[..., None], np.where(a + b > 1, 1 - b, b)[..., None]
    p0, p1, p2 = (g.flat[corners[:, k]][:, None] for k in range(3))
    edge = (p0 + (p1 - p0) * a + (p2 - p0) * b).reshape(-1, 3)
    edge_in = hairline_distance(edge, human)
    edge_n = [g.tree.find_nearest(Vector(p))[1] for p in edge]
    on, out, _f, _d = g.tree.find_nearest(c + Vector(knot) * s, 0.2)
    out = (out + Vector((0, 0.6, 0.15))).normalized()
    root = on + out * 0.006 * s
    if guides:
        lead = json.loads((Path(__file__).resolve().parents[1] / 'assets' / 'human-strands' / f'{human.id}-groom.json').read_text(encoding='utf-8'))
        root, out = Vector(lead['tie']), Vector(lead['axis']).normalized()

    def comb(p):                                                   # along the head: straight at the knot would point into it, or off it at the nape
        way = (root - p).normalized()
        _q, n, _f, _d = g.tree.find_nearest(p, 0.12)
        return (way - n * way.dot(n) * 0.9 - n * 0.12).normalized() if n else way
    def drawn(start, way_up, lift, width, column, thin, rows):
        """One lock from its root all the way to the knot."""
        path = g.guide(start, way_up, comb, lift * s * rng.uniform(0.85, 1.2), (Vector(start) - root).length * 1.5, stiff=9.0, fall=0.0, wave=0.02, step=0.005, stop=lambda p: (p - root).length < 0.012 * s)
        last = min(range(len(path)), key=lambda k: (path[k] - root).length)
        path, miss = path[:last + 1], root - path[last]              # never on past the knot
        if last < 3:
            return
        for k in range(last + 1):                                   # and what would pass beside it is drawn in over its second half
            t = max(0.0, 2 * k / last - 1)
            path[k] = g.clear_of(path[k] + miss * (t * t * (3 - 2 * t)) * max(0.0, 1 - 0.008 * s / max(miss.length, 1e-6)), lift * s)[0]
        g.card(path, width * s * rng.uniform(0.85, 1.2), column, thin, rows=rows, flat=lift < 0.003, twist=rng.gauss(0, 0.06), taper=max(0.018, 1.6 * width) * s)
    # Wide locks never make the edge. At the nape and behind the ears it is softest: there they start deeper in and more unevenly, and narrow ones thin out over the roots drawn on the skin.
    def nape(at):
        return np.array([ramp((p[1] - c.y) / s, -0.005, 0.025) * ramp((c.z - p[2]) / s, -0.030, 0.0) for p in at])
    low = nape(points)
    stray = edge_in + 0.007 * s * nape(edge) * np.array([rng.random() for _ in edge]) ** 3          # a few of the finest grow up to 7 mm below the line there
    broken = (ragged(points, inside, s, rng, deep=0.010) | (low > 0) & ragged(points, inside, s, rng, deep=0.020)) & (inside > (0.010 + 0.006 * low) * s)
    for lift, count, gap, width, columns, thin in ((0.0018, 330, 0.0080, 0.017, (0, 1), 0.0), (0.0034, 330, 0.0080, 0.015, (1, 2, 3), 0.15), (0.0050, 300, 0.0082, 0.013, (2, 3, 4), 0.45)):
        for i in poisson(points, broken * 1.0, count, gap * s, rng):
            drawn(points[i], normal[i], lift, width, rng.choice(columns), thin, 9)
    # The hairline: narrow locks that start here and there in the first centimetre and a half, and before them short fine hairs, thinner and sparser towards the bare skin.
    for i in poisson(edge, ragged(edge, edge_in, s, rng, deep=0.012) & (edge_in < 0.020 * s), 520, 0.0042 * s, rng):
        drawn(edge[i], edge_n[i], 0.0024, 0.0065, rng.choice((3, 4, 5)), 0.5, 8)
    for low, high, count, gap, width, shortest, longest, lift in ((0.000, 0.013, 1100, 0.0024, 0.0055, 0.026, 0.055, 0.0016), (-0.004, 0.006, 1700, 0.0016, 0.0038, 0.010, 0.026, 0.0010)):
        reach = stray if low < 0 else edge_in
        weight = np.clip((reach / s - low) / (0.5 * (high - low)), 0, 1) * (edge_in < high * s)
        for i in poisson(edge, weight, count, gap * s, rng):
            path = g.guide(edge[i], edge_n[i], comb, lift * s, rng.uniform(shortest, longest) * s, stiff=9.0, fall=0.0, wave=0.07, step=0.003)
            g.card(path, width * s * rng.uniform(0.7, 1.3), rng.choice((5, 6, 7)), 0.9, rows=3, flat=True, twist=rng.gauss(0, 0.05))
    # And a few hairs that got away.
    for i in poisson(points, (inside > 0.0) * 1.0, 45, 0.015 * s, rng):
        path = g.guide(points[i], normal[i], comb, rng.uniform(0.006, 0.010) * s, rng.uniform(0.05, 0.09) * s, stiff=2.0, fall=0.02, wave=0.10)
        g.card(path, 0.009 * s, 7, 1.0, rows=6)
    if guides:
        guided(g, lead, rng)
        return g.finish()
    side = Vector((1, 0, 0))
    up = out.cross(side).normalized()

    def coil(middle, axis, radius, count, wide, turns, rise, columns):
        """Strands wound round an axis on a ball."""
        a = axis.orthogonal().normalized()
        b = axis.cross(a)
        for _ in range(count):
            start, high, layer = rng.uniform(0, 6.28), rng.uniform(-0.92, 0.92), rng.uniform(0.86, 1.03)
            line = []
            for k in range(15):
                t = k / 14
                h = max(-0.97, min(0.97, high + rise * (t - 0.5)))
                w = start + turns * 6.28 * t
                line.append(middle + (axis * h + (a * math.cos(w) + b * math.sin(w)) * math.sqrt(1 - h * h)) * radius * layer)
            g.card(line, wide * rng.uniform(0.8, 1.2), rng.choice(columns), 0.3, rows=10, about=middle, bend=0.2)
    if not tail:
        coil(root + out * ball * 0.72 * s, out, ball * s, 170, 0.013 * s, 0.42, 0.35, (0, 1, 2, 3))
        return g.finish()
    coil(root + out * 0.006 * s, out, 0.0125 * s, 40, 0.009 * s, 0.5, 0.2, (0, 1, 2))                      # hair wound round the band
    for k in range(190):
        a, w = rng.uniform(0, 6.28), math.sqrt(rng.random())
        spread_ = (side * math.cos(a) + up * math.sin(a)) * w
        p, v, line, run = root + out * 0.008 * s + spread_ * 0.009 * s, (out + spread_ * 0.35).normalized(), [], 0.0
        length = tail * s * rng.uniform(0.72, 1.0)
        swing = Vector((rng.gauss(0, 1), rng.gauss(0, 1), 0)) * 0.05
        while run < length:
            line.append(p.copy())
            axis_x = root.x + spread_.x * 0.024 * s * (1 - 0.55 * run / length)
            v = (v + g.down * 0.26 + swing * math.sin(run * 40 + k) + Vector(((axis_x - p.x) * 6, 0, 0))).normalized()
            p, _n = g.clear_of(p + v * 0.008, (0.006 + 0.012 * (1 - w)) * s)
            run += 0.008
        g.card(line, 0.015 * s * rng.uniform(0.8, 1.2), rng.choice((1, 2, 3, 4) if w < 0.8 else (3, 4, 5, 6)), 0.2 + 0.6 * w, rows=13, twist=rng.gauss(0, 0.5))
    return g.finish()


def guided(g, lead, rng):
    """Ponytail and loose strands as cards along the guides of the strand hair: the same line, fullness and waves."""
    s, count = g.s, lead['points']
    lines, corners = np.array(lead['guides']).reshape(-1, count, 3), np.array(lead['triangles']).reshape(-1, 3)
    tail, loose = lines[:lead['tail']], lines[lead['tail']:]
    middle = tail.mean(0)
    full = np.linalg.norm(np.diff(middle, axis=0), axis=1).sum()
    along = np.linspace(0, 1, count)[:, None]
    rng = random.Random(f'tail of {g.h.id}')                  # its own chance: a change to the hair on the head must not throw the tail anew
    picks = [(corners[rng.randrange(len(corners))], np.array([rng.random() for _ in range(3)])) for _ in range(230)]
    offs = np.stack([np.tensordot(w / w.sum(), tail[t], 1) for t, w in picks]) - middle
    for off in offs - offs.mean(0):                           # the cards' middle is the strands' middle, which both are moved by
        outer = min(1.0, float(np.linalg.norm(off[count // 2])) / (0.024 * s))
        line = middle + off * (1 + 0.55 * np.clip(along / 0.3, 0, 1) * (1 - 0.35 * along))
        length = rng.uniform(0.62, 1.0)
        a, b = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
        run = along * 0.55
        line = line + 0.006 * s * np.clip(along / 0.6, 0, 1) * np.concatenate([np.sin(run * 47 + a), np.sin(run * 41 + b) * 0.5, np.sin(run * 44 + a * 2.3)], 1)
        at = np.linspace(0, length, 90)                        # `card` smooths its path: from few points it would cut the corner of the arch over the tie
        line = np.stack([np.interp(at, along[:, 0], line[:, j]) for j in range(3)], -1)
        g.card(line.tolist(), 0.017 * s * rng.uniform(0.8, 1.2), rng.choice((0, 1, 2, 3) if outer < 0.7 else (2, 3, 4, 5)), 0.15 + 0.6 * outer, rows=14, twist=rng.gauss(0, 0.5), tail=(0.0, TAIL_END * length), ends=0.74)
    seat = g.scalp[(g.inside[g.scalp] > 0.012 * s) & (g.inside[g.scalp] < 0.022 * s)]        # a loose strand starts well among the hair, for its pointed root does not show: one that starts on bare skin is drawn up to it
    for line in loose:
        near = g.co[seat[np.argmin(np.linalg.norm(g.co[seat] - line[0], axis=1))]]
        line = line + (near - line[0]) * (1 - np.clip(along / 0.45, 0, 1)) ** 2
        for _ in range(3):
            shift = np.array([rng.gauss(0, 0.004) for _ in range(3)]) * s
            at = np.linspace(0, rng.uniform(0.5, 1.0), 60)
            path = np.stack([np.interp(at, along[:, 0], line[:, j] + shift[j]) for j in range(3)], -1)
            path = [g.clear_of(Vector(p), 0.0050 * s)[0] if k < 24 else Vector(p) for k, p in enumerate(path)]           # over the hairline it lies on the skin
            g.card(path, 0.0045 * s * rng.uniform(0.7, 1.2), rng.choice((5, 6, 7)), 0.9, rows=8, twist=rng.gauss(0, 0.3), taper=0.02 * s)


def cut_of(make, **settings):
    return lambda *a: make(*a, **settings)


# A haircut is a line here. Close curls are not cards but shells: human_face.SHELLS.
STYLES = {
    'spread': spread,
    'bob': cut_of(fall, drop=0.122, rise=0.010, wave=0.070, curl=0.92, ends=0.030),
    'lob': cut_of(fall, parting=0.004, drop=0.158, rise=-0.004, reach=0.36, curl=0.4, wave=0.05),
    'long': cut_of(fall, parting=-0.018, drop=0.185, rise=-0.150, reach=0.52, curl=0.2, wave=0.05, clothes=0.022),
    'flowing': cut_of(fall, parting=0.016, drop=0.350, rise=-0.020, reach=0.72, curl=0.18, wave=0.06, clothes=0.022, forward=1, billow=(0.016, 0.125), ends=0.028),
    'curly': cut_of(fall, parting=-0.016, drop=0.235, rise=-0.055, reach=0.58, curl=0.0, wave=0.02, clothes=0.0, ringlet=(0.024, 0.040)),
    'short': cut_of(crop),
    'crew': cut_of(crop, side=0.012, top=0.026, stand=0.55, dense=1.9),
    'fringe': cut_of(crop, side=0.016, top=0.058, way='forward', stand=0.55, dense=1.2),
    'parted': cut_of(crop, side=0.018, top=0.074, way='across', stand=0.8, wave=0.03),
    'swept': cut_of(crop, side=0.050, top=0.095, way='back', stand=0.7, beside=1.0, wave=0.06),
    'pixie': cut_of(crop, side=0.030, top=0.068, way='diagonal', stand=0.6, beside=0.25, dense=1.2),
    'bun': cut_of(tied),
    'topknot': cut_of(tied, knot=(0.0, 0.055, 0.085), ball=0.026),
    'ponytail': cut_of(tied, knot=(0.0, 0.085, 0.045), tail=0.26, clothes=0.022),
    'guides': cut_of(tied, knot=(0.0, 0.068, 0.070), guides=True),
}

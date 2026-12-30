"""Stage 2 of the hero humans: wrap the MakeHuman topology onto the Blender Studio sculpts.

A non-rigid registration of the neutral MakeHuman body to the sculpt: landmarks first, then closest points with compatible normals under a smoothness
term that relaxes in steps. A character is the wrapped neutral plus the difference between the character's own MakeHuman body and the neutral one, so
every MakeHuman morph keeps working on the new anatomy. UVs, weights and vertex order never change.
  python tools/wrap.py
"""
import json
import os
import sys

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
WORK = os.path.join(ROOT, 'cache', 'humans')
SPEC = json.load(open(os.path.join(ROOT, 'assets', 'human-characters.json'), encoding='utf-8'))

# Face landmarks in pixels of a 900 px, 0.28 m orthographic view centred on (0, z0): (view, MakeHuman, sculpt). Front pixels are (x, z) of the left half
# of the face, side pixels (y + 0.03, z). Read by hand off gridded renders, good to about 1 mm; the closest-point steps take over from there.
Z0 = {'male': 1.565, 'female': 1.52}
FACE = {
    'male': dict(
        eye_in=('f', (503, 399), (510, 436)), eye_out=('f', (597, 392), (607, 427)), lid_up=('f', (550, 378), (557, 406)), lid_low=('f', (550, 407), (560, 440)),
        nose_tip=('f', (450, 505), (450, 530)), nose_base=('f', (450, 543), (450, 568)), ala=('f', (503, 518), (507, 548)), mouth=('f', (526, 621), (546, 656)),
        cupid=('f', (450, 588), (450, 628)), lip_low=('f', (450, 657), (450, 687)), chin=('f', (450, 720), (450, 760)), bridge=('f', (450, 400), (450, 425)),
        ear_top=('s', (400, 372), (435, 405)), lobe=('s', (375, 538), (390, 573)), ear_back=('s', (450, 430), (477, 470)), tragus=('s', (372, 462), (389, 510)),
        crown=('f', (450, 250), (450, 270)), brow=('f', (560, 340), (565, 375)), cheek=('f', (590, 500), (600, 530)), jaw=('s', (310, 640), (310, 690))),
    'female': dict(
        eye_in=('f', (502, 413), (510, 410)), eye_out=('f', (588, 411), (607, 405)), lid_up=('f', (545, 396), (558, 383)), lid_low=('f', (545, 428), (560, 421)),
        nose_tip=('f', (450, 512), (450, 503)), nose_base=('f', (450, 545), (450, 541)), ala=('f', (501, 522), (503, 520)), mouth=('f', (522, 618), (530, 626)),
        cupid=('f', (450, 588), (450, 590)), lip_low=('f', (450, 656), (450, 659)), chin=('f', (450, 712), (450, 730)), bridge=('f', (450, 410), (450, 400)),
        ear_top=('s', (410, 404), (425, 408)), lobe=('s', (375, 558), (364, 571)), ear_back=('s', (454, 460), (466, 465)), tragus=('s', (383, 482), (386, 490)),
        crown=('f', (450, 250), (450, 240)), brow=('f', (560, 360), (565, 345)), cheek=('f', (590, 510), (595, 510)), jaw=('s', (320, 640), (300, 650))),
}
FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')


def normals(co, tri):
    n = np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]])
    out = np.zeros_like(co)
    for k in range(3):
        np.add.at(out, tri[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def edges(tri):
    e = np.sort(np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0)


def cast(co, tri, origin, direction):
    """First triangle hit by a ray: the point and the triangle's corner nearest to it."""
    a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    e1, e2 = b - a, c - a
    p = np.cross(direction, e2)
    det = (e1 * p).sum(1)
    det[np.abs(det) < 1e-14] = np.nan
    s = origin - a
    u = (s * p).sum(1) / det
    q = np.cross(s, e1)
    v = (q @ direction) / det
    t = (e2 * q).sum(1) / det
    t[~((u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0))] = np.inf
    k = int(np.nanargmin(t))
    if not np.isfinite(t[k]):
        return None, None
    point = origin + direction * t[k]
    corner = tri[k][np.argmin(np.linalg.norm(co[tri[k]] - point, axis=1))]
    return point, corner


def pick(co, tri, view, pixel, z0):
    s = 0.28 / 900
    u, z = (pixel[0] - 450) * s, z0 - (pixel[1] - 450) * s
    if view == 'f':
        return cast(co, tri, np.array([u, -5.0, z]), np.array([0, 1.0, 0]))
    return cast(co, tri, np.array([5.0, u - 0.03, z]), np.array([-1.0, 0, 0]))


def tips(co, tri, start, inside, count, radius):
    """The `count` farthest geodesic local maxima from `start` among vertices `inside`: finger and toe tips."""
    e = edges(tri)
    e = e[inside[e[:, 0]] & inside[e[:, 1]]]
    d = np.linalg.norm(co[e[:, 0]] - co[e[:, 1]], axis=1)
    graph = coo_matrix((d, (e[:, 0], e[:, 1])), shape=(len(co),) * 2).tocsr()
    dist = dijkstra(graph, directed=False, indices=start)
    dist[~np.isfinite(dist)] = -1
    ids = np.flatnonzero(inside & (dist > 0))
    tree = cKDTree(co[ids])
    found = [i for k, i in enumerate(ids) if dist[i] >= dist[ids[tree.query_ball_point(co[i], radius)]].max()]
    found.sort(key=lambda i: -dist[i])
    return found[:count]


def digit_landmarks(hm, sculpt_co, sculpt_tri):
    """Pairs (MakeHuman vertex, sculpt point) for the left finger and toe tips."""
    names, pairs = list(hm['joint_names']), []
    wrist = hm['joint_head'][names.index('LeftHand')]
    inside = (sculpt_co[:, 0] > wrist[0] - 0.012) & (sculpt_co[:, 2] < wrist[2] + 0.01) & (sculpt_co[:, 2] > 0.5) & (sculpt_co[:, 0] > 0.27)
    start = int(np.argmin(np.linalg.norm(sculpt_co - wrist, axis=1) + 10 * ~inside))
    found = tips(sculpt_co, sculpt_tri, start, inside, 5, 0.012)
    tip = {}
    for f in FINGERS:
        j = names.index(f'LeftHand{f}3')
        w = hm['weights'][:, j] > 0.5
        axis = hm['joint_head'][j] - hm['joint_head'][names.index(f'LeftHand{f}2')]
        ids = np.flatnonzero(w)
        tip[f] = ids[np.argmax(hm['co'][ids] @ axis)]
    a = np.array([hm['co'][tip[f]] for f in FINGERS])
    b = sculpt_co[found]
    order = None
    # the thumb is the tip closest to the wrist; the rest keep their order along the row of fingers
    thumb = int(np.argmin(np.linalg.norm(b - wrist, axis=1)))
    row = a[4] - a[1]
    rest = sorted((k for k in range(5) if k != thumb), key=lambda k: b[k] @ row)
    order = [thumb, *rest]
    print('  finger tips moved', np.round(np.linalg.norm(a - b[order], axis=1), 3))
    pairs += [(tip[f], b[order[k]]) for k, f in enumerate(FINGERS)]
    # Toe tips on both meshes, paired from the big toe outwards.
    ankle = hm['joint_head'][names.index('LeftFoot')]
    rows = []
    for co, tri in ((hm['co'], hm['tri']), (sculpt_co, sculpt_tri)):
        inside = (co[:, 0] > 0.04) & (co[:, 2] < 0.12)
        rows.append(toe_tips(co, tri, inside, ankle))
    if len(rows[0]) == len(rows[1]) == 5:
        pairs += [(i, sculpt_co[j]) for i, j in zip(*rows)]
        print('  toe tips moved', np.round([np.linalg.norm(hm['co'][i] - sculpt_co[j]) for i, j in zip(*rows)], 3))
    else:
        print('  toe tips not found:', [len(r) for r in rows])
    return pairs


def toe_tips(co, tri, inside, ankle):
    """Five toe tips, big toe first: the most forward vertex of each toe, taking the toes as the islands left when the foot is cut behind the toe roots."""
    from scipy.sparse.csgraph import connected_components
    e = edges(tri)
    for back in np.arange(0.012, 0.05, 0.0015):
        # the toe roots run obliquely: the cut follows the line from the big toe's tip to the little toe's
        foot = np.flatnonzero(inside & (co[:, 1] < ankle[1] - 0.05))
        big = foot[np.argmin(co[foot, 1])]
        best = None
        for slope in (0.35, 0.5, 0.65, 0.8, 0.95):
            keep = np.zeros(len(co), bool)
            line = co[big, 1] + back + slope * np.maximum(co[foot, 0] - co[big, 0], 0)
            keep[foot[co[foot, 1] < line]] = True
            k = e[keep[e[:, 0]] & keep[e[:, 1]]]
            n, label = connected_components(coo_matrix((np.ones(len(k)), (k[:, 0], k[:, 1])), shape=(len(co),) * 2), directed=False)
            ids = np.flatnonzero(keep)
            groups = [ids[label[ids] == g] for g in np.unique(label[ids])]
            groups = [g for g in groups if np.ptp(co[g, 1]) > 0.006]
            if len(groups) == 5:
                best = groups
        if best:
            found = [g[np.argmin(co[g, 1])] for g in best]
            return sorted(found, key=lambda i: co[i, 0])
    return []


class Wrap:
    def __init__(self, co, tri, target_co, target_tri):
        self.rest, self.tri = co, tri
        self.target, self.target_n = target_co, normals(target_co, target_tri)
        self.tree = cKDTree(target_co)
        e = edges(tri)
        length = np.linalg.norm(co[e[:, 0]] - co[e[:, 1]], axis=1)
        w = np.clip(0.01 / np.maximum(length, 1e-4), 0.3, 6)
        n = len(co)
        m = len(e)
        grad = coo_matrix((np.r_[w, -w], (np.r_[np.arange(m), np.arange(m)], np.r_[e[:, 0], e[:, 1]])), shape=(m, n)).tocsr()
        self.stiff = (grad.T @ grad).tocsc()
        self.bend = (self.stiff @ self.stiff).tocsc()

    def solve(self, moved, stiffness, bending, landmark, pairs, reach, weight, free):
        """One step: displacement d with closest-point planes, landmarks and smoothness of the whole field."""
        n = normals(moved, self.tri)
        dist, q = self.tree.query(moved)
        facing = (n * self.target_n[q]).sum(1)
        use = (dist < reach) & (facing > 0.55) & ~free
        tn = self.target_n[q]
        plane = moved - tn * ((moved - self.target[q]) * tn).sum(1, keepdims=True)   # slide along the sculpt, do not snap to its vertices
        w = weight * use
        goal = plane - self.rest
        A = diags(w + 1e-6) + stiffness * self.stiff + bending * self.bend
        b = w[:, None] * goal
        if landmark:
            lw = np.zeros(len(w))
            lb = np.zeros_like(b)
            for i, p in pairs:
                lw[i] += landmark
                lb[i] += landmark * (p - self.rest[i])
            A = A + diags(lw)
            b = b + lb
        return self.rest + splu(A.tocsc()).solve(b), use, dist


def mirror(co, tree=None):
    """The partner of every vertex across x = 0 (the MakeHuman neutral is symmetric)."""
    tree = cKDTree(co)
    d, k = tree.query(co * [-1, 1, 1])
    return k, d.max()


def wrap(sex):
    hm, sc = np.load(os.path.join(WORK, f'neutral-{sex}.npz')), np.load(os.path.join(WORK, f'sculpt-{sex}.npz'))
    co, tri = hm['co'].copy(), hm['tri']
    # Work on an exactly symmetric source: the fit is then symmetric too, and asymmetry comes only from the character's morphs.
    twin, gap = mirror(co)
    print(sex, 'symmetry gap', gap)
    co = (co + co[twin] * [-1, 1, 1]) / 2
    target = sc['co']
    pairs = []
    for name, (view, a, b) in FACE[sex].items():
        _p, i = pick(co, tri, view, a, Z0[sex])
        q, _ = pick(target, sc['tri'], view, b, Z0[sex])
        if i is None or q is None:
            print('  no hit for', name)
            continue
        pairs.append((i, q))
    pairs += digit_landmarks({**hm, 'co': co}, target, sc['tri'])
    pairs += [(twin[i], p * [-1, 1, 1]) for i, p in pairs if twin[i] != i]
    names = list(hm['joint_names'])
    W = hm['weights']
    fingers = W[:, [k for k, n in enumerate(names) if 'Hand' in n and not n.endswith('Hand')]].sum(1)
    toes = W[:, [k for k, n in enumerate(names) if 'Toe' in n]].sum(1)
    # Skin inside the mouth, the nostrils and the eye sockets has no partner on the outside of the sculpt: smoothness carries it.
    n0 = normals(co, tri)
    solid = Wrap(co, tri, target, sc['tri'])
    out = cast_inside(co, tri, n0, W[:, names.index('Head')] > 0.5)
    print('  vertices without a partner', out.sum())
    moved = co
    for stiffness, bending, landmark, reach in [(60, 0, 400, 0.0), (30, 0, 300, 0.06), (12, 0, 200, 0.05), (5, 0.2, 120, 0.04), (2, 0.2, 60, 0.03), (0.8, 0.2, 20, 0.025), (0.3, 0.1, 6, 0.02), (0.12, 0.06, 1, 0.02), (0.05, 0.03, 0, 0.015), (0.02, 0.01, 0, 0.012), (0.01, 0.003, 0, 0.01), (0.006, 0.001, 0, 0.008)]:
        for _ in range(3):
            weight = 1 - 0.75 * np.clip(fingers, 0, 1) - 0.3 * np.clip(toes, 0, 1) * (1 - np.clip(fingers, 0, 1))
            moved, use, dist = solid.solve(moved, stiffness, bending, landmark, pairs, reach, weight, out)
            moved = (moved + moved[twin] * [-1, 1, 1]) / 2
        print(f'  stiffness {stiffness}: used {use.mean():.2f}, mean gap {dist[use].mean() * 1000 if use.any() else 0:.2f} mm, 95% {np.percentile(dist[use], 95) * 1000 if use.any() else 0:.2f} mm')
    return hm, co, moved, sc


def cast_inside(co, tri, n, head):
    """Head vertices whose outward ray meets the head again within 25 mm: the mouth, the nostrils, the sockets behind the lids."""
    flag = np.zeros(len(co), bool)
    ids = np.flatnonzero(head & (co[:, 1] < -0.03))
    sub = tri[head[tri].any(1)]
    for i in ids:
        p, _ = cast(co, sub, co[i] + n[i] * 4e-4, n[i])
        if p is not None and np.linalg.norm(p - co[i]) < 0.025:
            flag[i] = True
    return flag


def move_joints(hm, before, after):
    """Joints follow the mean displacement of the skin around them."""
    W, parent = hm['weights'], hm['joint_parent']
    head, tail = hm['joint_head'].copy(), hm['joint_tail'].copy()
    shift = np.zeros_like(head)
    for j in range(len(head)):
        w = W[:, j] * (W[:, parent[j]] if parent[j] >= 0 else 1)
        near = np.exp(-((before - head[j]) ** 2).sum(1) / 0.06 ** 2)
        w = w * near + 1e-6 * near * W[:, j] + 1e-12
        shift[j] = ((after - before) * w[:, None]).sum(0) / w.sum()
    return head + shift, tail + shift


def uv_islands(hm):
    """Island of every face, numbered by size order of appearance in the MakeHuman layout, and its UV box."""
    from scipy.sparse.csgraph import connected_components
    start = np.r_[0, np.cumsum(hm['size'])]
    key = np.unique(np.c_[hm['loops'], np.round(hm['uv'] * 1e5).astype(int)], axis=0, return_inverse=True)[1].ravel()
    a = key
    b = np.concatenate([np.roll(key[start[i]:start[i + 1]], 1) for i in range(len(start) - 1)])
    _n, label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(key.max() + 1,) * 2), directed=False)
    return label[key[start[:-1]]]


def island_kind(hm, island):
    """'head', 'hidden' (mouth interior, eye sockets) or 'body' for every face."""
    start = np.r_[0, np.cumsum(hm['size'])]
    face_of = np.repeat(np.arange(len(hm['size'])), hm['size'])
    kind = np.zeros(len(island), int)
    for g in np.unique(island):
        uv = hm['uv'][island[face_of] == g]
        lo, hi = uv.min(0), uv.max(0)
        if lo[0] > 0.6 and hi[1] > 0.7:
            kind[island == g] = 1
        elif (lo[0] > 0.74 and hi[1] < 0.16) or (hi[0] < 0.17 and lo[1] > 0.5 and hi[1] < 0.66):
            kind[island == g] = 2
    return kind


def similarity(a, b):
    """Scale, turn and move that bring points `a` closest to `b`."""
    ma, mb = a.mean(0), b.mean(0)
    u, s, vt = np.linalg.svd((b - mb).T @ (a - ma) / len(a))
    flip = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    turn = u @ flip @ vt
    scale = (s * np.diag(flip)).sum() / ((a - ma) ** 2).sum(1).mean()
    return scale, turn, mb - scale * turn @ ma


NECK_BLEND = 0.075          # metres along the skin over which a picture face turns into our body


def put_face(face, co, own, fuller=None):
    """A picture face on the finished body `co`: its points at double density in the body's place, how far each body
    point follows it (1 on the head, falling to 0 down the neck along the skin), its blink, eyeballs and brows."""
    f = np.load(os.path.join(ROOT, 'assets', 'human-faces', face, 'face.npz'))
    raw = f['points']
    known = (raw != -32768).all(1)
    points = raw * float(f['step']) + f['origin']
    n = len(co)
    head = own['weights'][:, list(own['joint_names']).index('Head')]
    s, turn, move = similarity(points[:n][head > 0.999], co[head > 0.999])
    points = s * points @ turn.T + move
    e = edges(own['tri'])
    length = np.linalg.norm(co[e[:, 0]] - co[e[:, 1]], axis=1)
    graph = coo_matrix((np.r_[length, length], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    way = dijkstra(graph, indices=np.flatnonzero(head > 0.97), min_only=True, limit=NECK_BLEND * 1.5)
    t = np.clip(way / NECK_BLEND, 0, 1)
    weight = 1 - t * t * (3 - 2 * t)
    assert known[:n][weight > 0].all()
    gap = np.linalg.norm(points[:n] - co, axis=1) * 1000
    band = (weight > 0.02) & (weight < 0.98)
    joined = np.where(weight[:, None] > 0, co + weight[:, None] * (points[:n] - co), co)
    in_band = band[e].any(1)
    stretch = np.linalg.norm(joined[e[:, 0]] - joined[e[:, 1]], axis=1)[in_band] / length[in_band]
    print(f'  face {face}: scale {s:.4f}, head moved {np.median(gap[weight == 1]):.1f} mm (95% {np.percentile(gap[weight == 1], 95):.1f}), join {band.sum()} points with a gap of '
          f'{np.median(gap[band]):.1f} mm (most {gap[band].max():.1f}), edges stretched {np.percentile(stretch, 1):.2f} to {np.percentile(stretch, 99):.2f}')
    eyes = f['eyes']
    fit = points
    if fuller:
        # Softer in the cheek and along the jaw than the picture, by a millimetre or two: `cheek`, `jaw` and `lips` in millimetres. The shapes charbaby fitted go by the picture's own points.
        middle = (s * turn @ eyes[0][:3] + s * turn @ eyes[1][:3]) / 2 + move
        points = points.copy()
        for key, (x, y, z), r, way in (('cheek', (0.045, 0.004, -0.050), 0.021, (0.75, -0.65, -0.05)), ('jaw', (0.046, 0.026, -0.086), 0.023, (0.88, -0.25, -0.40)), ('lips', (0.0, -0.022, -0.070), 0.013, (0.0, -1.0, 0.0))):
            for side in ((1, -1) if x else (1,)):
                w = np.exp(-((fit - middle - np.array([side * x, y, z])) ** 2).sum(1) / r ** 2)
                points += fuller.get(key, 0) * 1e-3 * w[:, None] * np.array([side * way[0], way[1], way[2]]) / np.linalg.norm(way)
        joined = np.where(weight[:, None] > 0, co + weight[:, None] * (points[:n] - co), co)
    return joined, dict(face_points=points, face_fit=fit, face_weight=weight, face_pairs=f['pairs'], face_blink=s * (f['blink'].sum(0) * 1e-6) @ turn.T, **{'look_' + k: s * (f[k] * 1e-6) @ turn.T for k in ('smile', 'brow') if k in f}, brows=f['brows'] * [s, s, s, 1], face_ears=np.unpackbits(f['ears'])[:len(raw)].astype(bool),
                        **{'eye_' + k: s * turn @ p[:3] + move for k, p in zip('LR', eyes)}, eye_radius=s * eyes[:, 3].mean())


def main():
    only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else None
    for sex in ('male', 'female'):
        if only and not any(SPEC['characters'][c].get('base') == sex for c in only):
            continue
        hm, base, moved, sc = wrap(sex)
        kind = island_kind(hm, uv_islands(hm))
        closed = np.load(os.path.join(WORK, f'closed-{sex}.npz'))['co'] - hm['co']
        np.savez(os.path.join(WORK, f'wrapped-{sex}.npz'), co=moved, base=base, tri=hm['tri'])
        for cid, c in SPEC['characters'].items():
            if c.get('base') != sex or (only and cid not in only):                  # an `actor` entry wears another person's body
                continue
            own = np.load(os.path.join(WORK, cid + '.npz'))
            co = own['co'] + c['sculpt'] * (moved - base)
            head, tail = move_joints({**own}, own['co'], co)
            eye = {}
            scale = c['height'] / co[:, 2].max()
            # The sculpt's eyeballs move with the skin of the lids around them.
            for side in 'LR':
                centre = sc['eye_' + side]
                centre = np.array([0.0329 if side == 'L' else -0.0329, centre[1], centre[2]])
                ring = np.argsort(np.linalg.norm(moved - centre, axis=1))[:90]
                eye['eye_' + side] = (centre + (co[ring] - moved[ring]).mean(0)) * scale
            shape = co * scale
            if c.get('face'):
                shape, own_face = put_face(c['face'], shape, own, c.get('fuller'))
                eye.update(own_face)
            np.savez(os.path.join(WORK, cid + '-shaped.npz'), co=shape, joint_head=head * scale, joint_tail=tail * scale, scale=scale, kind=kind, closed=closed * scale, **eye)
            print(cid, 'scale', round(scale, 4), {k: np.round(eye[k], 4).tolist() for k in ('eye_L', 'eye_R')})


if __name__ == '__main__':
    main()

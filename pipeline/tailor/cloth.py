"""Shared parts of modelled clothes: sections of the body, fields to lay cloth on, grids, cuts and bone weights. Blender's axes: the figure faces -y, its left is +x, z is up; metres."""
import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.spatial import ConvexHull, cKDTree
from skimage.measure import marching_cubes

ANGLES = np.linspace(-np.pi, np.pi, 361)[:-1]          # round an upright axis: 0 is the front, +90 degrees the wearer's left


def ease(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Body:
    def __init__(self, path):
        z = np.load(path)
        self.co, self.posed, self.tri, self.turns = z['fitted'].astype(float), z['posed'].astype(float), z['tri'], z['turns']
        self.bones, self.weights = [str(b) for b in z['bones']], z['weights'].astype(float)
        self.joint = dict(zip(self.bones, z['joints'].astype(float)))
        self.arm = self.share('Arm', 'Hand')
        self.head = self.share('Head')

    def share(self, *parts):
        return self.weights[:, [i for i, b in enumerate(self.bones) if any(p in b for p in parts)]].sum(1)

    def section(self, point, normal, keep=None):
        """Points where a plane cuts the skin."""
        d = (self.co - point) @ normal
        e = np.concatenate([self.tri[:, [0, 1]], self.tri[:, [1, 2]]])
        if keep is not None:
            e = e[keep[e].all(1)]
        e = e[d[e[:, 0]] * d[e[:, 1]] < 0]
        t = d[e[:, 0]] / (d[e[:, 0]] - d[e[:, 1]])
        return self.co[e[:, 0]] + (self.co[e[:, 1]] - self.co[e[:, 0]]) * t[:, None]

    def pose(self, co, share):
        m = np.einsum('ij,jkl->ikl', share, self.turns)
        return np.einsum('ikl,il->ik', m[:, :3, :3], co) + m[:, :3, 3]

    def follow(self, co, among, spread=0.022, near=160):
        """Bone weights for cloth at `co`: a soft mean over the skin near it. A function of the place alone, so layers that lie on each other move alike."""
        ids = np.flatnonzero(among)
        far, at = cKDTree(self.co[ids]).query(co, near, workers=-1)
        w = np.exp(-(far - far[:, :1]) * (far + far[:, :1]) / (2 * spread ** 2))
        share = np.einsum('ij,ijk->ik', w / w.sum(1, keepdims=True), self.weights[ids][at])
        return share / share.sum(1, keepdims=True)


def radii(points, centre):
    """Distance from `centre` to the convex outline of flat points, for every one of ANGLES."""
    hull = points[ConvexHull(points).vertices] - centre
    way = np.c_[np.sin(ANGLES), -np.cos(ANGLES)]
    a, b = hull, np.roll(hull, -1, 0)
    n = np.c_[(b - a)[:, 1], -(b - a)[:, 0]]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    d, c = (n * a).sum(1), way @ n.T
    return np.where(c > 1e-6, d / np.maximum(c, 1e-6), 9).min(1)


class Field:
    """Signed distance to a solid, negative inside, on a grid."""
    def __init__(self, value, low, cell):
        self.value, self.low, self.cell = value, np.asarray(low, float), cell

    @classmethod
    def lathe(cls, z, r, cy, cell=0.0025, blur=2.0, margin=0.03):
        """The solid with radii r[z, angle] round the axis (0, cy[z])."""
        wide = r.max() + margin
        low = np.array([-wide, cy.min() - wide, z[0] - margin])
        n = np.ceil((np.array([wide, cy.max() + wide, z[-1] + margin]) - low) / cell).astype(int)
        mask = np.zeros(n, np.uint8)
        for k in range(n[2]):
            h = low[2] + k * cell
            if z[0] <= h <= z[-1]:
                i = np.interp(h, z, np.arange(len(z)))
                a, t = int(i), i - int(i)
                b = min(a + 1, len(z) - 1)
                rr, c = r[a] * (1 - t) + r[b] * t, cy[a] * (1 - t) + cy[b] * t
                p = np.c_[c - rr * np.cos(ANGLES) - low[1], rr * np.sin(ANGLES) - low[0]] / cell
                img = np.zeros((n[0], n[1]), np.uint8)
                cv2.fillPoly(img, [np.round(p * 16).astype(np.int32)], 1, shift=4)
                mask[:, :, k] = img
        d = distance_transform_edt(mask == 0) - distance_transform_edt(mask)
        return cls(gaussian_filter((d - np.sign(d) * 0.5).astype(np.float32), blur) * cell, low, cell)

    def __call__(self, p):
        return map_coordinates(self.value, ((np.asarray(p) - self.low) / self.cell).reshape(-1, 3).T, order=1, mode='nearest').reshape(np.shape(p)[:-1])

    def way(self, p, h=0.004):
        g = np.stack([self(p + d) - self(p - d) for d in np.eye(3) * h], -1)
        return g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)

    def lay(self, p, lift, rounds=12):
        """The points moved on to the surface, `lift` above it."""
        p = np.array(p, float)
        for _ in range(rounds):
            p -= self.way(p) * (self(p) - lift)[..., None]
        return p

    def over(self, p, lift):
        """Only what lies lower than `lift` is moved out to it."""
        p = np.array(p, float)
        for _ in range(8):
            p += self.way(p) * np.maximum(lift - self(p), 0)[..., None]
        return p

    def under(self, p, deep):
        """Only what stands out further than `deep` below the surface is moved in to it."""
        p = np.array(p, float)
        for _ in range(8):
            p -= self.way(p) * np.maximum(self(p) + deep, 0)[..., None]
        return p

    def front(self, x, z, lift=0.0):
        """Where a look from straight ahead at (x, z) meets the surface."""
        x, z = np.broadcast_arrays(np.asarray(x, float), z)
        ys = np.arange(-0.24, 0.10, 0.002)
        v = self(np.stack([np.repeat(x[..., None], len(ys), -1), np.broadcast_to(ys, x.shape + ys.shape), np.repeat(z[..., None], len(ys), -1)], -1)) - lift
        i = np.maximum((v < 0).argmax(-1), 1)
        a, b = np.take_along_axis(v, i[..., None] - 1, -1)[..., 0], np.take_along_axis(v, i[..., None], -1)[..., 0]
        return np.stack([x, ys[i - 1] + 0.002 * a / np.maximum(a - b, 1e-9), z], -1)

    def mesh(self, step=2):
        v = self.value[::step, ::step, ::step]
        co, tri, *_ = marching_cubes(v, 0.0)
        return co * self.cell * step + self.low, tri


class Part:
    """A piece of cloth: points, triangles, cloth coordinates in metres, the dye's place, what carries it, and how many of its points are not lining."""
    def __init__(self, name, slot, co, tri, uv, carrier='trunk', whole=None):
        self.name, self.slot, self.co, self.tri, self.uv, self.carrier, self.whole = name, slot, np.asarray(co, float), np.asarray(tri), np.asarray(uv, float), carrier, whole


def grid(points, closed=False, flip=False):
    """Triangles of a sheet of points [rows, columns, 3]; `closed` joins the last column to a copy of the first."""
    if closed:
        points = np.concatenate([points, points[:, :1]], 1)
    r, c = points.shape[:2]
    i = np.arange(r * c).reshape(r, c)
    a, b, d, e = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
    short = np.linalg.norm(points.reshape(-1, 3)[a] - points.reshape(-1, 3)[e], axis=1) < np.linalg.norm(points.reshape(-1, 3)[b] - points.reshape(-1, 3)[d], axis=1)
    tri = np.where(short[:, None, None], np.stack([np.c_[a, b, e], np.c_[a, e, d]], 1), np.stack([np.c_[a, b, d], np.c_[b, e, d]], 1)).reshape(-1, 3)
    along = lambda q, axis: np.concatenate([np.zeros_like(q[:1] if axis == 0 else q[:, :1])[..., 0], np.cumsum(np.linalg.norm(np.diff(q, axis=axis), axis=-1), axis)], axis)
    uv = np.stack([along(points, 1), along(points, 0)], -1)
    return points.reshape(-1, 3), tri[:, ::-1] if flip else tri, uv.reshape(-1, 2)


def spline(points, count, closed=False, where=None):
    """An even walk along a smooth curve through the points."""
    p = np.asarray(points, float)
    if closed:
        p = np.r_[p, p[:1]]
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** 0.5)]
    c = CubicSpline(t, p, bc_type='periodic' if closed else 'natural')
    fine = c(np.linspace(0, t[-1], 2000))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    s /= s[-1]
    where = np.linspace(0, 1, count) if where is None else np.asarray(where)
    return np.stack([np.interp(where, s, fine[:, k]) for k in range(p.shape[1])], -1)


def cut(co, tri, uv, f):
    """What lies where f is below 0; triangles across the line are cut on it."""
    inside = f[tri] < 0
    whole, across = inside.all(1), inside.any(1) & ~inside.all(1)
    new, more, made, out = [], [], {}, [tri[whole]]

    def on(a, b):
        key = (min(a, b), max(a, b))
        if key not in made:
            t = f[key[0]] / (f[key[0]] - f[key[1]])
            made[key] = len(co) + len(new)
            new.append(co[key[0]] + (co[key[1]] - co[key[0]]) * t)
            more.append(uv[key[0]] + (uv[key[1]] - uv[key[0]]) * t)
        return made[key]
    extra = []
    for t, i in zip(tri[across].tolist(), inside[across].tolist()):
        k = next(k for k in range(3) if i[k] != i[(k + 1) % 3] and i[k] != i[(k + 2) % 3])
        a, b, c = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
        p, q = on(a, b), on(a, c)
        extra += [[a, p, q]] if i[k] else [[p, b, c], [p, c, q]]
    if extra:
        out.append(np.array(extra))
        co, uv = np.r_[co, np.array(new)], np.r_[uv, np.array(more)]
    return tidy(co, np.concatenate(out), uv)


def tidy(co, tri, uv, grain=2e-5):
    """Points at one place with one cloth coordinate are one; what no triangle uses goes."""
    key = np.c_[np.round(co / grain), np.round(uv / 1e-3)].astype(np.int64)
    _, first, to = np.unique(key, axis=0, return_index=True, return_inverse=True)
    tri = to.reshape(-1)[tri]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    used, tri = np.unique(tri, return_inverse=True)
    return co[first][used], tri.reshape(-1, 3), uv[first][used]


def one_place(co, grain=2e-5):
    """For every point the first point that lies where it does."""
    _, first, to = np.unique(np.round(co / grain).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return first[to.reshape(-1)]


def normals(co, tri, same=None):
    same = one_place(co) if same is None else same
    n, f = np.zeros_like(co), np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]])
    for k in range(3):
        np.add.at(n, same[tri[:, k]], f)
    n = n[same]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def hem(co, tri, uv, where=None, thick=0.0022, deep=0.016):
    """Folds the open edges in, `where` they are asked for: a rounded edge as thick as two layers of cloth, then the lining for some centimetres."""
    same = one_place(co)
    t = same[tri]
    sides = {(a, b) for f in t for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}
    rim = [(a, b) for a, b in sides if (b, a) not in sides]
    if where is not None:
        ok = where(co)
        rim = [(a, b) for a, b in rim if ok[a] and ok[b]]
    ids = sorted({i for e in rim for i in e})
    if not ids:
        return co, tri, uv
    place, n = {i: k for k, i in enumerate(ids)}, normals(co, tri, same)[ids]
    after, before = {}, {}
    for a, b in rim:
        after[a], before[b] = b, a
    p = co[ids]
    along = np.array([co[after.get(i, i)] - co[before.get(i, i)] for i in ids])
    inward = np.cross(n, along)                       # the open edge runs with the cloth on its left
    inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-9)
    for _ in range(4):
        inward = np.array([inward[k] * 2 + inward[place[after.get(i, i)]] + inward[place[before.get(i, i)]] for k, i in enumerate(ids)])
        inward /= np.maximum(np.linalg.norm(inward, axis=1, keepdims=True), 1e-9)
    rings, base, new, coord = [(-0.4, 0.5), (0.2, 1.0), (deep / thick, 1.0)], np.array(ids), [co], [uv]
    count, more, last = len(co), [], base
    for a, b in rings:
        new.append(p + inward * a * thick - n * b * thick)
        coord.append(uv[ids] + [[0, a * thick]])
        here = np.arange(len(ids)) + count
        count += len(ids)
        for i, j in rim:
            i, j = place[i], place[j]
            more += [[last[j], last[i], here[i]], [last[j], here[i], here[j]]]
        last = here
    return np.concatenate(new), np.r_[tri, np.array(more)], np.concatenate(coord)

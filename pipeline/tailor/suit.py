"""A tailored single-breasted jacket with shirt, tie and trousers, cut on one person: python tailor/suit.py <body.npz of generator/blender/tailor_body.py> <out folder>
Everything is made in the fitting pose and left-right alike, then carried into the pose the model ships in. tailor/dress.mjs puts it on the finished model."""
import json
import os
import subprocess
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from cloth import ANGLES, Body, Field, Part, cut, ease, grid, hem, normals, one_place, radii, spline

HERE = os.path.dirname(os.path.abspath(__file__))
JACKET, TROUSERS, SHOES, SHIRT, TIE = range(5)      # places in the person's `look.cloth.colors`
HEM, BREAK, LOW_BUTTON = 0.800, 1.140, 1.018        # heights of the jacket's hem, of the point where the lapels part, of the lower button
OVER = {'lapel', 'collar', 'flap', 'jet', 'welt', 'square', 'button', 'knot', 'blade', 'leaf', 'lace', 'cap', 'facing'}
UNDER = {'shell', 'upper'}
TIED = {'knot', 'blade', 'button', 'square', 'welt', 'flap', 'jet'}
LAP = 0.017                                         # how far a front reaches past the middle
RING = np.array([0, -0.0205, 1.5495]), np.array([0, -0.4856, 0.8742])      # the neck's plane: middle and direction


def circle(centre, radius, count):
    a = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return centre + radius * np.c_[np.cos(a), np.sin(a)]


# ------------------------------------------------------------------ the solids that cloth lies on

def trunk(body):
    """Radii of the trunk's outline from the hips to the neck, as cloth spans it: convex at every height, and even over the height."""
    z = np.arange(0.76, 1.605, 0.005)
    keep = (body.arm < 0.5) | ((np.abs(body.co[:, 0]) < 0.207) & (body.co[:, 2] > 1.36))
    keep &= body.head < 0.5
    sections = [body.section(np.array([0, 0, h]), np.array([0, 0, 1.0]), keep) for h in z]
    sections = [s[(np.abs(s[:, 0]) < 0.215) & ((h < 1.52) | (s[:, 1] > -0.10))] for s, h in zip(sections, z)]
    cy = gaussian_filter1d([(s[:, 1].min() + s[:, 1].max()) / 2 for s in sections], 6)
    r = np.stack([radii(s[:, :2], np.array([0, c])) for s, c in zip(sections, cy)])
    r = (r + r[:, (-np.arange(360)) % 360]) / 2                      # both sides alike
    return z, r, cy


def solids(body):
    z, r, cy = trunk(body)
    a = np.abs(ANGLES)
    front, side, back = np.cos(ANGLES).clip(0) ** 2, np.sin(ANGLES) ** 2, (-np.cos(ANGLES)).clip(0) ** 2
    h = lambda *p: np.interp(z, *np.array(p).T)[:, None]
    low = z < 1.36
    calm = r.copy()
    calm[low] = gaussian_filter1d(r, 5, axis=0)[low]
    shirt = gaussian_filter1d(calm + 0.0045, 1.2, axis=0)
    room = (front * h((0.78, 0.030), (0.95, 0.022), (1.12, 0.016), (1.25, 0.015), (1.42, 0.013), (1.50, 0.011), (1.6, 0.010))
            + side * h((0.78, 0.024), (0.92, 0.021), (1.12, 0.020), (1.30, 0.016), (1.42, 0.012), (1.485, 0.013), (1.53, 0.014), (1.6, 0.010))
            + back * h((0.78, 0.022), (0.92, 0.012), (1.12, 0.034), (1.30, 0.012), (1.42, 0.012), (1.6, 0.010)))
    outer = calm + room
    # The skirt of the jacket hangs from the hips and does not go in under the seat.
    hip = np.searchsorted(z, 0.93)
    for i in range(hip - 1, -1, -1):
        outer[i] = np.maximum(outer[i], outer[i + 1] - 0.0002 + 0.0006 * side)
    outer = gaussian_filter1d(outer, 3, axis=0)
    outer = gaussian_filter1d(outer, 3, axis=1, mode='wrap')
    # Pads: the shoulder is carried out and up a little.
    lift = ease(1.40, 1.47, z) * 0.008
    raised = np.stack([np.interp(z - lift[i], z, np.arange(len(z)))[i] for i in range(len(z))])
    i0 = raised.astype(int)
    outer = outer[i0] * (1 - (raised - i0))[:, None] + outer[np.minimum(i0 + 1, len(z) - 1)] * (raised - i0)[:, None]
    J = Field.lathe(z, outer, cy, blur=2.6)
    S = Field.lathe(z, shirt, cy, blur=1.6)
    S.value = np.maximum(S.value, J(np.stack(np.meshgrid(*(S.low[k] + S.cell * np.arange(n) for k, n in enumerate(S.value.shape)), indexing='ij'), -1).astype(np.float32)).astype(np.float32) + 0.0075)
    return J, S, (z, outer, cy)


class Neck:
    """The neck as a ring: `at(angle, height, off)` lies `off` from the skin at `height` along it. Angle 0 is the front, +90 degrees the left."""
    def __init__(self, body):
        self.c, self.n = RING
        self.n = self.n / np.linalg.norm(self.n)
        self.f = np.cross(self.n, [1.0, 0, 0])
        self.f *= -np.sign(self.f[1])                              # forward, in the plane
        self.heights, rows = np.arange(0.018, 0.047, 0.004), []
        for h in self.heights:
            p = body.section(self.c + self.n * h, self.n) - self.c
            q = np.c_[p[:, 0], -(p @ self.f)]
            q = q[np.hypot(*q.T) < 0.10]
            r = radii(q, np.zeros(2))
            r = np.minimum(r, 0.078 + 0.0 * r)
            rows.append(gaussian_filter1d((r + r[(-np.arange(360)) % 360]) / 2, 5, mode='wrap'))
        self.r = gaussian_filter1d(np.array(rows), 1, axis=0)

    def at(self, angle, height, off):
        angle, height, off = np.broadcast_arrays(np.asarray(angle, float), height, off)
        i = np.clip((height - self.heights[0]) / 0.004, 0, len(self.heights) - 1.001)
        k = (angle + np.pi) / (2 * np.pi) * 360 % 360
        a, b, u, v = i.astype(int), k.astype(int), i % 1, k % 1
        R = lambda x, y: self.r[x, y % 360]
        r = (R(a, b) * (1 - v) + R(a, b + 1) * v) * (1 - u) + (R(a + 1, b) * (1 - v) + R(a + 1, b + 1) * v) * u + off
        return self.c + self.n * height[..., None] + r[..., None] * (np.sin(angle)[..., None] * [1.0, 0, 0] + np.cos(angle)[..., None] * self.f)


# ------------------------------------------------------------------ the jacket

GORGE, TIP, NOTCH, POINT = np.array([0.067, 1.497]), np.array([0.139, 1.442]), 0.58, np.array([0.019, 0.034])      # seen from the front: where the roll line meets the collar, the lapel's tip, the notch's share of that line, and the collar's point from the notch


def roll(z):
    """x of the line the left lapel folds on, seen from the front."""
    return np.interp(z, [BREAK, GORGE[1]], [-LAP, GORGE[0]]) + 0.004 * np.sin(np.pi * np.clip((z - BREAK) / (GORGE[1] - BREAK), 0, 1))


def edge_of(z):
    """x of the left front's edge under the lapel: straight past the buttons, then away in a curve."""
    t = np.clip((LOW_BUTTON - 0.022 - z) / (LOW_BUTTON - 0.022 - HEM), 0, 1)
    round_ = np.clip((t - 0.72) / 0.28, 0, 1)
    return -LAP + 0.036 * t ** 1.8 + 0.058 * (1 - np.sqrt(1 - round_ ** 2 * 0.998))


def hem_at(p):
    return HEM + 0.006 * ease(0.0, 0.12, p[:, 1])


def fold_line(neck, J):
    """Where the jacket's collar turns over: from the left gorge round behind the neck to the right one."""
    g = J.front(GORGE[0], np.array(GORGE[1]), 0.0035)
    left = [g, *neck.at(np.radians([72, 100, 130, 157]), np.array([0.0115, 0.0185, 0.0212, 0.0220]), np.array([0.0245, 0.0212, 0.0205, 0.0200]))]
    return np.array([*left, neck.at(np.pi, 0.022, 0.0200), *[p * [-1, 1, 1] for p in left[::-1]]])


def lapel(J, side):
    """Rows run from the break up the roll line, columns from the roll outwards."""
    rows, z = 46, None
    t = np.linspace(0, 1, rows)
    z = BREAK + (GORGE[1] - BREAK) * t
    inner = np.c_[roll(z), z]
    # The outer edge: a long shallow curve from the break to the tip.
    a, b = inner[0], TIP
    line = a + (b - a) * t[:, None] ** 0.94
    out = np.array([(b - a)[1], -(b - a)[0]]) / np.linalg.norm(b - a)
    outer = line + out * (0.012 * np.sin(np.pi * t ** 0.8))[:, None]
    outer[-1] = TIP
    u = np.array([0.0, 0.012, 0.04, 0.09, 0.17, 0.27, 0.38, 0.5, 0.62, 0.74, 0.85, 0.94, 0.985, 1.0])
    flat = inner[:, None] * (1 - u[None, :, None]) + outer[:, None] * u[None, :, None]
    lift = 0.0032 + 0.0035 * np.exp(-((u - 0.06) / 0.08) ** 2) * np.sin(np.pi * np.clip(t, 0.02, 0.98))[:, None] ** 0.3
    lift[:, 0] = 0.0004
    lift[:, 1] = 0.0022
    p = J.front(flat[..., 0], flat[..., 1], 0.0) + J.way(J.front(flat[..., 0], flat[..., 1], 0.0)) * lift[..., None]
    p[:, 0, 0] += 0.0015
    p[:, 1, 0] -= 0.0022
    p[:, 2, 0] -= 0.0014
    under = p[:, -1] * 0.75 + p[:, -3] * 0.25
    under = J.lay(under, 0.0006)
    p = np.concatenate([p, J.lay(p[:, -1], 0.0016)[:, None], under[:, None]], 1)
    # The upper end is turned under as well.
    end = J.lay(p[-1] + [0, 0, 0.0], 0.0006) * 0.94 + J.lay(p[-3], 0.0006) * 0.06
    p = np.concatenate([p, end[None]], 0)
    if side < 0:
        p = p * [-1, 1, 1]
    co, tri, uv = grid(p, flip=side < 0)
    if side < 0:                                                     # its lower end goes in under the left front
        co, tri, uv = cut(co, tri, uv, co[:, 0] - np.where(co[:, 2] < 1.30, roll(np.maximum(co[:, 2], BREAK)) + 0.0030, 9.0))
    lean = np.arctan2(*(GORGE - [-LAP, BREAK]))
    uv = np.c_[uv[:, 0] * np.cos(lean) + uv[:, 1] * np.sin(lean), uv[:, 1] * np.cos(lean) - uv[:, 0] * np.sin(lean)]
    return Part('lapel', JACKET, co, tri, uv)


def collar(neck, J, fold):
    """The turned-down leaf and the stand behind it, in one sheet: rows go round the neck, columns from inside the neck over the fold down to the edge."""
    count = 121
    F = spline(fold, count)
    s = np.linspace(0, 1, count)
    near = np.minimum(s, 1 - s)
    notch = GORGE + (TIP - GORGE) * NOTCH
    point = notch + POINT
    lay = lambda q: J.front(q[0], np.array(q[1]), 0.0060)
    # From the point the edge runs over the shoulder and round the back, four centimetres below the fold.
    way = np.c_[0 * F[:, 0], 0 * F[:, 0], 0 * F[:, 0] - 0.80] + (F - (neck.c + neck.n * ((F - neck.c) @ neck.n)[:, None])) * [1, 1, 0] / 0.10 * 0.62
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    q = F.copy()
    for _ in range(21):
        q = J.over(q + way * 0.002, 0.0058)
    k = 13                                                            # of the rows, how many the end takes
    at = lambda x: q[int(round(x * (count - 1)))]
    round_ = spline([lay(point), lay(point + [0.004, 0.022]), at(0.27), at(0.36), at(0.5), at(0.64), at(0.73), lay(point + [0.004, 0.022]) * [-1, 1, 1], lay(point) * [-1, 1, 1]], count - 2 * k)
    end = np.array([lay(notch + POINT * t) for t in np.linspace(0, 1, k + 1)[:-1]])
    E = np.concatenate([end, round_, end[::-1] * [-1, 1, 1]])
    E = J.lay(E, 0.0058)
    u = np.array([0.0, 0.03, 0.09, 0.18, 0.3, 0.44, 0.58, 0.72, 0.85, 0.95, 1.0])
    leaf = F[:, None] * (1 - u[None, :, None]) + E[:, None] * u[None, :, None]
    leaf = J.over(leaf, 0.0050 + 0.0008 * np.ones(len(u)))
    out = (F - neck.c) * [1, 1, 0]
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    full = ease(0.03, 0.16, near)[:, None]
    leaf[:, 1] += out * 0.0024 * full + [0, 0, 0.0004]
    leaf[:, 2] += out * 0.0026 * full
    leaf[:, 3] += out * 0.0016 * full
    ways = J.way(leaf[:, -1])
    turned = [leaf[:, -1] - ways * 0.0022, leaf[:, -2] - ways * 0.0040]
    # The stand goes down inside, close to the shirt's collar.
    down = [F - out * 0.0030 * full - neck.n * h * full - out * h * 0.25 * full - ways * 0.0012 * (1 - full) for h in (0.0015, 0.006, 0.012, 0.019)]
    p = np.stack([*down[::-1], *np.moveaxis(leaf, 1, 0), *turned], 1)
    co, tri, uv = grid(p)
    return Part('collar', JACKET, co, tri, uv[:, ::-1])


def shell(J, neck, fold):
    """Two fronts that lap, joined down the middle of the back above the vent."""
    co, tri = J.mesh(2)
    parts = []
    axis = lambda p: np.arctan2(p[:, 0], -(p[:, 1] + 0.01))
    F = spline(fold, 400)
    ring = np.arctan2(F[:, 0], -(F[:, 1] - neck.c[1]))
    order = np.argsort(ring)
    reach = np.hypot(F[:, 0], F[:, 1] - neck.c[1])
    for side in (1, -1):
        c, t = (co, tri) if side > 0 else (co * [-1, 1, 1], tri[:, ::-1])
        uv = np.c_[axis(c) * 0.165 * np.interp(c[:, 2], [0.8, 1.1, 1.4], [1.12, 1.0, 1.12]), c[:, 2]]
        ahead = c[:, 1] < -0.02
        x = np.where(c[:, 2] > BREAK, roll(np.minimum(c[:, 2], 1.6)) + 0.0015, edge_of(c[:, 2]))
        lap = np.where(c[:, 1] > 0.0, 0.0, x)
        if True:                                                     # behind, the vent's two edges lap
            open_ = (c[:, 1] > 0) & (c[:, 2] < 0.985)
            lap = np.where(open_, 0.0, lap)
        f = lap - c[:, 0]
        c, t, uv = cut(c, t, uv, f)
        c, t, uv = cut(c, t, uv, hem_at(c) - c[:, 2])
        # The hole for the neck lies inside the collar's fold.
        a = np.arctan2(c[:, 0], -(c[:, 1] - neck.c[1]))
        r = np.interp(a, ring[order], reach[order], period=2 * np.pi) - 0.0020 + 0.0100 * ease(np.radians(40), np.radians(85), np.abs(a))
        f = np.where(c[:, 2] > GORGE[1] - 0.004, r - np.hypot(c[:, 0], c[:, 1] - neck.c[1]), -1.0)
        c, t, uv = cut(c, t, uv, f)
        if side > 0:                                                 # the left front lies on the right one
            much = (1 - ease(0.03, 0.075, c[:, 0])) * (c[:, 1] < -0.02) * (1 - ease(BREAK - 0.004, BREAK + 0.05, c[:, 2]))
            c = c + J.way(c) * (0.0032 * much)[:, None]
        behind = (c[:, 1] > 0) & (c[:, 2] < 0.985) & (c[:, 0] < 0.03)
        c = c + J.way(c) * (side * 0.0014 * behind * ease(0.985, 0.965, c[:, 2]) * (1 - ease(0.0, 0.03, c[:, 0])))[:, None]
        if side < 0:
            c, t, uv = c * [-1, 1, 1], t[:, ::-1], uv * [-1, 1]
        parts.append((c, t, uv))
    (a, ta, ua), (b, tb, ub) = parts
    co, tri, uv = np.r_[a, b], np.r_[ta, tb + len(a)], np.r_[ua, ub]
    whole = len(co)
    co, tri, uv = hem(co, tri, uv, where=lambda p: (p[:, 2] < BREAK + 0.004) | (p[:, 2] < HEM + 0.01))
    return Part('shell', JACKET, co, tri, uv, whole=whole)


def tube(line, half, side, fore, count=40, turn=0.0):
    """Rings round a line: `half` the radii along `side` and `fore` at every point of it."""
    way = np.gradient(line, axis=0)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    s = np.asarray(side, float) - way * (way @ side)[:, None]
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    f = np.cross(way, s)
    f *= np.sign(f @ fore)[:, None]
    a = np.linspace(0, 2 * np.pi, count, endpoint=False) + turn
    return line[:, None] + s[:, None] * (np.cos(a)[None, :, None] * half[:, None, None, 0]) + f[:, None] * (np.sin(a)[None, :, None] * half[:, None, None, 1])


def sleeve_line(body, count, low, high=0.0):
    """The middle of the arm from the shoulder's end to `low` metres short of the wrist."""
    J = body.joint
    p, q, w = J['LeftArm'], J['LeftForeArm'], J['LeftHand']
    arm = body.share('LeftArm', 'LeftForeArm') > 0.6
    mid = []
    for h in np.linspace(1.33, 0.965, 9):
        s = body.section(np.array([0, 0, h]), np.array([0, 0, 1.0]), arm)
        mid.append([*(s[:, :2].min(0) + s[:, :2].max(0)) / 2, h])
    end = w + (w - q) / np.linalg.norm(w - q) * 0.03
    path = np.array([p + [-0.036, 0.000, 0.040], p + [0.004, 0.000, 0.001], *mid[1:], end])
    fine = spline(path, 400)
    fine = gaussian_filter1d(fine, 14, axis=0, mode='nearest')
    d = np.linalg.norm(fine - w, axis=1)
    stop = d.argmin() - int(low / (np.linalg.norm(np.diff(fine, axis=0), axis=1).mean()))
    return np.stack([np.interp(np.linspace(0, stop, count), np.arange(400), fine[:, k]) for k in range(3)], -1)


def sleeves(body):
    parts = []
    rows = 60
    line = sleeve_line(body, rows, 0.014)
    t = np.linspace(0, 1, rows)
    half = np.stack([np.interp(t, [0, 0.05, 0.12, 0.22, 0.4, 0.55, 0.75, 1], [0.034, 0.050, 0.0575, 0.0580, 0.0540, 0.0510, 0.0460, 0.0405]),
                     np.interp(t, [0, 0.05, 0.12, 0.22, 0.4, 0.55, 0.75, 1], [0.046, 0.064, 0.0725, 0.0725, 0.0650, 0.0600, 0.0545, 0.0490])], -1)
    half = gaussian_filter1d(half, 2, axis=0, mode='nearest')
    ring = tube(line, half, [1.0, 0, 0.2], [0, -1.0, 0], 44, np.pi / 2 * 0)
    # Cloth gives where the arm bends: shallow folds in front of the elbow, and a longer one over the forearm.
    a = np.linspace(0, 2 * np.pi, 44, endpoint=False)
    out = ring - line[:, None]
    out /= np.linalg.norm(out, axis=2, keepdims=True)
    inside = np.exp(-(((a - np.pi / 2 - 0.5 + np.pi) % (2 * np.pi) - np.pi) / 1.0) ** 2)
    slant = t[:, None] + 0.030 * np.cos(a - 0.6)[None]
    fold = sum(d * np.exp(-((slant - m) / w) ** 2) for m, w, d in ((0.515, 0.020, -0.0032), (0.560, 0.018, 0.0022), (0.600, 0.022, -0.0024), (0.47, 0.022, 0.0018)))
    ring = ring + out * (fold * inside[None])[..., None]
    for side in (1, -1):
        p = ring * [side, 1, 1]
        co, tri, uv = grid(p, closed=True, flip=side < 0)
        uv = uv * [1, -1] + [0, 2.0]
        whole = len(co)
        co, tri, uv = hem(co, tri, uv, where=lambda q: q[:, 2] < 1.05, deep=0.03)
        parts.append(Part('sleeve', JACKET, co, tri, uv, 'arm', whole=whole))
        # The shirt's cuff, a finger's breadth longer.
        l = sleeve_line(body, 80, 0.002)[-8:]
        h = np.stack([np.full(8, 0.0365), np.full(8, 0.0430)], -1)
        c = tube(l, h, [1.0, 0, 0.2], [0, -1.0, 0], 36) * [side, 1, 1]
        co, tri, uv = grid(c, closed=True, flip=side < 0)
        whole = len(co)
        co, tri, uv = hem(co, tri, uv, where=lambda q, e=l[-1]: np.linalg.norm(np.abs(q) - np.abs(e), axis=1) < 0.047, thick=0.0016, deep=0.03)
        parts.append(Part('cuff', SHIRT, co, tri, uv, 'arm', whole=whole))
        # Three small buttons at the back of the cuff.
        for k in range(3):
            i = rows - 5 - 3 * k
            b = 44 * 3 // 4 + 5
            at, n = p[i, b], out[i, b] * [side, 1, 1]
            down = p[i + 1, b] - p[i, b]
            parts.append(button(at + n * 0.0004, n, down, 0.0062, 'arm'))
    return parts


def button(at, n, down, radius, carrier='trunk', thick=0.0026):
    n = n / np.linalg.norm(n)
    v = -(down - n * (down @ n))
    v /= np.linalg.norm(v)
    u = np.cross(v, n)
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    rings = [(1.0, -0.2), (1.0, 0.65), (0.93, 1.0), (0.80, 0.98), (0.70, 0.72), (0.30, 0.68), (0.02, 0.68)]
    p = np.stack([at + n * h * thick + (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v) * radius * r for r, h in rings])
    co, tri, uv = grid(p, closed=True)
    if np.einsum('ij,j->i', np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]]), n).sum() < 0:
        tri = tri[:, ::-1]
    return Part('button', SHOES, co, tri, uv, carrier)


def patch(J, middle, wide, tall, lift, corner, tilt=0.0, name='flap', slot=JACKET, cols=20, rows=9):
    """A sewn-on piece with rounded lower corners, laid round the trunk. `middle` is (angle, height)."""
    axis = np.array([0, -0.01])
    u, v = np.linspace(-1, 1, cols), np.linspace(0, 1, rows)
    s = np.sign(u) * (1 - (1 - np.abs(u)) ** 1.5)
    v = 1 - (1 - v) ** 1.5
    drop = v[:, None] * tall
    x = s[None] * wide / 2
    beyond = np.clip(np.abs(x) - (wide / 2 - corner), 0, None)
    cap = tall - corner + np.sqrt(np.maximum(corner ** 2 - beyond ** 2, 0)) if corner else np.full_like(x, tall)
    y = np.minimum(drop, 1e9) * cap / tall
    r0 = 0.19
    a = np.broadcast_to(middle[0] + x / r0, y.shape)
    z = middle[1] - y + x * tilt
    way = np.stack([np.sin(a), -np.cos(a), 0 * a], -1)
    p = np.stack([way[..., 0] * r0, axis[1] + way[..., 1] * r0, z], -1)
    p = J.lay(p, lift, 25)
    p[..., 2] = p[..., 2] * 0 + z
    p = J.lay(p, lift, 4)
    low = lambda q: J.lay(q, 0.0002, 6)
    p = np.concatenate([low(p[:1]), p, low(p[-1:])], 0)
    p = np.concatenate([low(p[:, :1]), p, low(p[:, -1:])], 1)
    co, tri, uv = grid(p)
    n = J.way(co[tri[:, 0]])
    if (np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]]) * n).sum() < 0:
        tri = tri[:, ::-1]
    return Part(name, slot, co, tri, uv * [1, -1] + [0.3 + middle[0], 1.0])


def details(J):
    parts = []
    for side in (1, -1):
        parts.append(patch(J, (side * 0.86, 0.968), 0.150, 0.052, 0.0030, 0.014, tilt=-0.05 * side))
        parts.append(patch(J, (side * 0.86, 0.9745), 0.153, 0.0065, 0.0016, 0.0, tilt=-0.05 * side, name='jet', rows=4))
    parts.append(patch(J, (0.66, 1.356), 0.098, 0.022, 0.0026, 0.0, tilt=0.10, name='welt', rows=5))
    # A white handkerchief, folded straight: a narrow band over the welt.
    parts.append(patch(J, (0.685, 1.3660), 0.074, 0.013, 0.0018, 0.0, tilt=0.10, name='square', slot=SHIRT, rows=4))
    for z in (LOW_BUTTON + 0.100, LOW_BUTTON):
        at = J.front(0.0, np.array(z), 0.0040)
        parts.append(button(at, J.way(at), np.array([0, 0, -1.0]), 0.0100))
    return parts


# ------------------------------------------------------------------ shirt and tie

def shirt(S, J, neck):
    co, tri = S.mesh(2)
    uv = co[:, [0, 2]].copy()
    h = lambda p: (p - neck.c) @ neck.n
    for f in (lambda p: p[:, 1] - 0.02, lambda p: np.abs(p[:, 0]) - 0.135, lambda p: 1.055 - p[:, 2], lambda p: h(p) - 0.026):
        co, tri, uv = cut(co, tri, uv, f(co))
    parts = [Part('front', SHIRT, co, tri, uv)]
    # The band round the neck, then the leaf that turns down over the tie.
    n = 96
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    back = (1 - np.cos(a)) / 2
    top = 0.034 + 0.008 * back
    band = np.stack([neck.at(a, 0.012 + 0 * a, 0.0062), neck.at(a, 0.020 + 0 * a, 0.0046), neck.at(a, top - 0.006, 0.0040), neck.at(a, top, 0.0042), neck.at(a, top + 0.0008, 0.0030), neck.at(a, top - 0.004, 0.0024)])
    co, tri, uv = grid(band, closed=True, flip=True)
    parts.append(Part('band', SHIRT, co, tri, uv))
    gap, n = np.radians(9), 101
    a = np.linspace(gap, 2 * np.pi - gap, n)
    back, near = (1 - np.cos(a)) / 2, np.minimum(a, 2 * np.pi - a)
    top = 0.034 + 0.008 * back
    F = neck.at(a, top + 0.0016, 0.0076)
    long = 0.040 + 0.030 * (1 - np.clip((near - gap) / np.radians(62), 0, 1))
    side = np.sign(np.sin(a))
    out = (F - neck.c) - neck.n * ((F - neck.c) @ neck.n)[:, None]
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    ahead = (1 - ease(np.radians(9), np.radians(70), near))[:, None]
    way = np.c_[side * 0.40, 0 * side - 0.10, 0 * side - 0.82]
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    u = np.array([0.0, 0.05, 0.13, 0.25, 0.40, 0.56, 0.72, 0.87, 1.0])
    # Behind and at the sides the leaf goes down close round the neck; in front it spreads over the shirt.
    down = neck.at(a[:, None], (top + 0.0012)[:, None] - u[None] * long[:, None] * 0.96, 0.0076 + 0.0026 * u[None])
    p = down * (1 - ahead[:, None]) + ahead[:, None] * (F[:, None] + way[:, None] * (u[None] * long[:, None])[..., None]) + out[:, None] * (0.0032 * np.sin(np.pi * np.clip(u * 2.2, 0, 1)))[None, :, None]
    p = S.over(p, 0.0040)
    much = (ease(np.radians(14), np.radians(40), near)[1:-1, None, None]) * 0.5      # not the points' own edges
    for _ in range(12):
        p[1:-1, 1:] += ((p[:-2, 1:] + p[2:, 1:]) / 2 - p[1:-1, 1:]) * much
    ahead_ = (p[..., 2] < 1.50) & (np.abs(p[..., 0]) > roll(p[..., 2]) - 0.004)
    p[ahead_] = J.under(p[ahead_], 0.0012)                           # its points go in under the lapels
    # Kept off the neck's own band.
    turned = lambda edge, inner: edge * 0.9 + inner * 0.1 - S.way(edge) * 0.0016
    p = np.concatenate([(F - out * 0.0022 - neck.n * 0.004)[:, None], p, turned(p[:, -1], p[:, -2])[:, None]], 1)
    p = np.concatenate([turned(p[:1], p[1:2]), p, turned(p[-1:], p[-2:-1])])
    co, tri, uv = grid(p, flip=False)
    parts.append(Part('leaf', SHIRT, co, tri, uv[:, ::-1]))
    return parts


def tie(S, neck):
    """A four-in-hand: a tapering knot, a dimple, and the blade that disappears behind the buttons."""
    throat = neck.at(0.0, 0.031, 0.0)
    top = np.array([0, throat[1] - 0.0080, throat[2] + 0.0025])
    z0, tall = top[2], 0.040
    rows, cols = 19, 25
    s = np.linspace(-1, 1, cols)
    parts = []
    t = np.linspace(0, 1, rows)
    z = z0 - tall * t
    wide = np.interp(t, [0, 0.12, 0.85, 1], [0.0180, 0.0205, 0.0145, 0.0130])
    wide = gaussian_filter1d(wide, 1.5, mode='nearest')
    base = S.front(0 * z, z, 0.004)[:, 1]
    base = np.minimum(np.interp(t, [0, 1], [top[1], base[-1]]), base + 0.001)
    deep = np.interp(t, [0, 0.15, 0.7, 1], [0.0070, 0.0115, 0.0105, 0.0060])
    x = wide[:, None] * np.sin(s * np.pi / 2)[None] + 0.0016 * (t[:, None] - 0.5)
    y = base[:, None] - deep[:, None] * np.sqrt(np.maximum(1 - (np.abs(np.sin(s * np.pi / 2)) ** 2.6), 0))[None]
    knot = np.stack([x, y, np.broadcast_to(z[:, None], x.shape) + 0.0022 * s[None] * (1 - t[:, None])], -1)
    lid = knot[:1] * [0.86, 1, 1] + [0, 0.0045, -0.0006]
    foot = knot[-1:] * [0.88, 1, 1] + [0, 0.0035, 0.0010]
    co, tri, uv = grid(np.concatenate([lid, knot, foot]), flip=True)
    lean = np.radians(20)
    turned = lambda uv, a: np.c_[uv[:, 0] * np.cos(a) - uv[:, 1] * np.sin(a), uv[:, 0] * np.sin(a) + uv[:, 1] * np.cos(a)]
    parts.append(Part('knot', TIE, co, tri, turned(uv, lean)))
    rows = 34
    z = np.linspace(z0 - tall + 0.004, 1.066, rows)
    d = (z[0] - z) / (z[0] - z[-1])
    wide = np.interp(d, [0, 0.10, 0.35, 1], [0.0112, 0.0160, 0.0245, 0.0390])
    x = wide[:, None] * s[None]
    p = S.front(x, np.broadcast_to(z[:, None], x.shape), 0.0036)
    p[..., 1] = np.minimum(p[..., 1], S.front(0 * z, z, 0.0036)[:, None, 1] + 0.0028 * np.abs(s) ** 2)      # it bridges the chest's hollow and is stiffer than the shirt
    dimple = np.exp(-(s / 0.30) ** 2)[None] * np.exp(-(d / 0.13) ** 2)[:, None]
    p[..., 1] += -0.0040 * np.exp(-(d / 0.10) ** 2)[:, None] - 0.0012 * (1 - s ** 4)[None] + 0.0052 * dimple
    edge = [p[:, :1] + [0.0012, 0.0022, 0], p[:, -1:] + [-0.0012, 0.0022, 0]]
    co, tri, uv = grid(np.concatenate([edge[0], p, edge[1]], 1), flip=True)
    parts.append(Part('blade', TIE, co, tri, turned(uv, -np.pi / 4)))
    return parts


# ------------------------------------------------------------------ trousers

def trousers(body, outline):
    """Two legs, each a tube with a pressed crease; above the crotch each is half of the seat, closed down the middle."""
    parts = []
    zs = np.r_[np.linspace(0.062, 0.12, 6), np.linspace(0.14, 0.72, 34), np.linspace(0.74, 1.05, 20)]
    keep = (body.arm < 0.5) & (body.co[:, 0] > -0.004)
    leg = []
    for h in zs:
        s = body.section(np.array([0, 0, h]), np.array([0, 0, 1.0]), keep)
        leg.append(s if h > 0.09 else s[s[:, 1] > -0.02])
    heights = np.array([0.055, 0.10, 0.50, 0.80, 1.06])
    centre = np.c_[np.interp(zs, heights, [0.1085, 0.1085, 0.112, 0.092, 0.080]), np.interp(zs, [0.055, 0.12, 0.30, 0.52, 0.80, 1.06], [0.034, 0.034, 0.028, 0.002, -0.026, -0.030])]
    centre = gaussian_filter1d(centre, 1.5, axis=0, mode='nearest')
    r = []
    for h, s, c in zip(zs, leg, centre):
        wide, deep = np.interp(h, [0.055, 0.30, 0.52, 0.70, 0.80], [0.0540, 0.0580, 0.0670, 0.0800, 0.088]), np.interp(h, [0.055, 0.30, 0.52, 0.70, 0.80], [0.0680, 0.0690, 0.0730, 0.0880, 0.100])
        own = 1 / ((np.abs(np.sin(ANGLES)) / wide) ** 2.25 + (np.abs(np.cos(ANGLES)) / deep) ** 2.25) ** (1 / 2.25)
        r.append(np.maximum(own, radii(s[:, :2], c) + 0.007))
    r = np.array(r)
    # What stands out below hangs from what stands out above it: no cloth goes in under the seat or the calf.
    for i in range(len(zs) - 2, -1, -1):
        r[i] = np.maximum(r[i], (r[i + 1] - (zs[i + 1] - zs[i]) * 0.16) * (zs[i] > 0.12))
    r = gaussian_filter1d(gaussian_filter1d(r, 1.6, axis=0, mode='nearest'), 5, axis=1, mode='wrap')
    crease = np.exp(-(ANGLES / 0.10) ** 2) + np.exp(-((np.abs(ANGLES) - np.pi) / 0.10) ** 2)
    r += (0.0052 * ease(0.92, 0.70, zs))[:, None] * crease[None]
    a = np.linspace(-np.pi, np.pi, 64, endpoint=False)
    # Close to the creases the points lie denser.
    a = a - 0.42 * np.sin(2 * a) / 2
    ring = np.stack([np.interp(a, ANGLES, row, period=2 * np.pi) for row in r])
    way = np.stack([np.sin(a), -np.cos(a)], -1)
    p = np.zeros((len(zs), len(a), 3))
    p[..., :2] = centre[:, None] + ring[..., None] * way[None]
    p[..., 2] = zs[:, None]
    # Inside the jacket the outline of the trunk holds.
    z, outer, cy = outline
    for i, h in enumerate(zs):
        if h > 0.77:
            q = p[i, :, :2] - [0, np.interp(h, z, cy)]
            far, ang = np.hypot(*q.T), np.arctan2(q[:, 0], -q[:, 1])
            row = np.array([np.interp(h, z, outer[:, k]) for k in range(360)])
            room = np.interp(ang, ANGLES, row, period=2 * np.pi) - 0.0085
            body_ = np.interp(h, [0.77, 0.80], [0.012, 0.0])
            p[i, :, :2] = q * np.minimum(1, (room + body_) / np.maximum(far, 1e-6))[:, None] + [0, np.interp(h, z, cy)]
    middle = 0.0004 + 0.010 * ease(0.79, 0.69, zs)
    p[..., 0] = np.maximum(p[..., 0], middle[:, None])
    # One soft break over the shoe, and a hem that falls to the heel.
    front = np.cos(a).clip(0)[None]
    for m, w, d in ((0.150, 0.016, 0.0050), (0.118, 0.014, -0.0028), (0.195, 0.022, -0.0022)):
        p[..., 1] += d * np.exp(-((zs[:, None] + 0.012 * np.sin(a)[None] - m) / w) ** 2) * front ** 0.7 * -1
    low = ease(0.14, 0.062, zs)[:, None]
    p[..., 2] += low * (0.018 * front - 0.012 * (-np.cos(a)).clip(0)[None])
    for side in (1, -1):
        co, tri, uv = grid(p * [side, 1, 1], closed=True, flip=side < 0)
        whole = len(co)
        co, tri, uv = hem(co, tri, uv, where=lambda q: q[:, 2] < 0.2, thick=0.0020, deep=0.010)
        parts.append(Part('leg', TROUSERS, co, tri, uv, 'leg', whole=whole))
    # Socks: a stride lifts the hem.
    zs = np.linspace(0.060, 0.26, 9)
    ring = []
    for h in zs:
        s = body.section(np.array([0, 0, h]), np.array([0, 0, 1.0]), keep)
        s = s[s[:, 1] > (-0.03 if h < 0.09 else -0.2)]
        c = (s[:, :2].min(0) + s[:, :2].max(0)) / 2
        rr = np.interp(np.linspace(-np.pi, np.pi, 28, endpoint=False), ANGLES, radii(s[:, :2], c) + 0.0022, period=2 * np.pi)
        w = np.linspace(-np.pi, np.pi, 28, endpoint=False)
        ring.append(np.c_[c[0] + rr * np.sin(w), c[1] - rr * np.cos(w), np.full(28, h)])
    for side in (1, -1):
        co, tri, uv = grid(np.array(ring) * [side, 1, 1], closed=True, flip=side < 0)
        parts.append(Part('sock', TROUSERS, co, tri, uv, 'foot'))
    return parts


# ------------------------------------------------------------------ shoes

def shoes(body):
    """Plain cap-toe shoes on a leather sole, with the laces' rungs on the instep; the trousers cover the rest."""
    foot = body.co[(body.co[:, 0] > 0) & (body.co[:, 2] < 0.14)]
    flat = foot[foot[:, 2] < 0.03][:, :2]
    way = np.linalg.eigh(np.cov((flat - flat.mean(0)).T))[1][:, 1]
    way = way if way[1] < 0 else -way
    left = np.array([-way[1], way[0]])                               # in the foot's own frame it faces -y and +x is its left
    start, middle = (flat @ way).min(), ((flat @ left).min() + (flat @ left).max()) / 2
    P = np.c_[foot[:, :2] @ left - middle, -(foot[:, :2] @ way - start), foot[:, 2]]
    L = -P[:, 1].min()
    back = lambda p: np.concatenate([(p[..., :1] + middle) * left + (-p[..., 1:2] + start) * way, p[..., 2:]], -1)
    z = np.arange(0.000, 0.112, 0.002)
    cy = np.interp(z, [0, 0.030, 0.075, 0.112], [-L * 0.50, -L * 0.47, -L * 0.30, -L * 0.235])
    rows = []
    for h, c in zip(z, cy):
        s = P[np.abs(P[:, 2] - max(h, 0.006)) < 0.004]
        r = radii(s[:, :2], np.array([0, c])) + 0.0045
        rows.append(r)
    r = np.array(rows)
    toe = np.clip(np.cos(ANGLES), 0, 1) ** 6
    r += 0.012 * toe[None] * (1 - ease(0.012, 0.040, z))[:, None]
    for i in range(len(z) - 2, -1, -1):                              # nothing goes in under what stands over it
        r[i] = np.maximum(r[i], r[i + 1] - 0.0004)
    r = gaussian_filter1d(gaussian_filter1d(r, 2.5, axis=0, mode='nearest'), 7, axis=1, mode='wrap')
    U = Field.lathe(z, r, cy, cell=0.0016, blur=2.4, margin=0.012)
    parts = []
    co, tri = U.mesh(2)
    welt = lambda y: np.interp(-y / L, [0, 0.25, 0.42, 0.62, 1.1], [0.0085, 0.0080, 0.0050, 0.0012, 0.0030])
    uv = np.c_[co[:, 0], co[:, 1]]
    co, tri, uv = cut(co, tri, uv, welt(co[:, 1]) - 0.002 - co[:, 2])
    co, tri, uv = cut(co, tri, uv, co[:, 2] - 0.092)
    pieces = [('upper', co, tri, uv)]
    # The sole: the outline at the ground, three millimetres wider, drawn in at the waist.
    a = np.linspace(-np.pi, np.pi, 96, endpoint=False)
    c = cy[3]
    line = np.interp(a, ANGLES, r[3], period=2 * np.pi)
    o = np.c_[np.sin(a) * line, c - np.cos(a) * line]
    n = np.c_[np.sin(a), -np.cos(a)]
    at = -o[:, 1] / L
    o[:, 0] *= 1 - 0.10 * np.exp(-((at - 0.38) / 0.13) ** 2)
    top = welt(o[:, 1])
    ring = lambda grow, h: np.c_[o + n * grow, h]
    floor = np.full(len(a), -0.0068) + 0.0065 * ease(0.86, 1.10, at) ** 2
    heel = 1 - ease(0.255, 0.265, at)
    low = floor * heel + (top - 0.0062) * (1 - heel) * (at < 0.66) + floor * (1 - heel) * (at >= 0.66)
    mix = ease(0.42, 0.66, at)
    low = floor * heel + (1 - heel) * ((top - 0.0062) * (1 - mix) + floor * mix)
    rings = [ring(-0.006, top + 0.0006), ring(0.0022, top + 0.0006), ring(0.0032, top - 0.0004), ring(0.0032, top - 0.0045), ring(0.0026, np.minimum(top - 0.0052, low + 0.0004)), ring(0.0016, low), ring(-0.012, low), ring(-0.030, low)]
    mid = np.c_[np.tile([[0.0, 0.0]], (len(a), 1)) * 0, low]
    mid[:, 1] = o[:, 1]
    sole = np.array([*rings, mid])
    co, tri, uv = grid(sole, closed=True, flip=True)
    pieces.append(('sole', co, tri, uv))
    # The heel's front face: the ground outline drops there within a few points, so it is there already. The cap's edge and the rungs lie on the upper.
    def over(name, points, lift, wide, deep, cols=5):
        d = np.gradient(points, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        m = U.way(points)
        w = np.cross(m, d)
        s = np.linspace(-1, 1, cols)
        g = points[:, None] + w[:, None] * (s[None, :, None] * wide / 2)
        g = U.lay(g, 0.0) + U.way(g) * (lift + deep * np.sqrt(np.maximum(1 - s ** 2, 0)))[None, :, None]
        co, tri, uv = grid(g, flip=True)
        if (np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]]) * U.way(co[tri[:, 0]])).sum() < 0:
            tri = tri[:, ::-1]
        pieces.append((name, co, tri, uv))

    def across(at_, half, count, bend=0.0):
        x = np.linspace(-half, half, count)
        y = -L * at_ + bend * (x / max(half, 1e-6)) ** 2
        p = np.stack([x, y, np.full(count, 0.12)], -1)
        h = np.linspace(0.11, 0.004, 100)
        v = U(np.stack([np.repeat(x[:, None], 100, 1), np.repeat(y[:, None], 100, 1), np.repeat(h[None], count, 0)], -1))
        i = np.maximum((v < 0).argmax(1), 1)
        p[:, 2] = h[i]
        return U.lay(p, 0.0)
    over('cap', across(0.785, 0.043, 40, -0.006), -0.0004, 0.0030, 0.0011)
    for k, at_ in enumerate((0.455, 0.500, 0.545, 0.590)):
        over('lace', across(at_, 0.0125 - 0.0008 * k, 14), 0.0004, 0.0052, 0.0019)
    for s in (1, -1):                                                # the edges of the lacing
        x = s * np.linspace(0.0120, 0.0080, 14)
        y = -L * np.linspace(0.40, 0.635, 14)
        h = np.linspace(0.11, 0.004, 100)
        v = U(np.stack([np.repeat(x[:, None], 100, 1), np.repeat(y[:, None], 100, 1), np.repeat(h[None], 14, 0)], -1))
        over('facing', U.lay(np.c_[x, y, h[np.maximum((v < 0).argmax(1), 1)]], 0.0), -0.0003, 0.0030, 0.0011)
    for name, co, tri, uv in pieces:
        co = back(co)
        if np.linalg.det(np.c_[left, -way]) < 0:
            tri = tri[:, ::-1]
        for s in (1, -1):
            parts.append(Part(name, SHOES, co * [s, 1, 1], tri if s > 0 else tri[:, ::-1], uv, 'foot'))
    return parts


# ------------------------------------------------------------------ carried into the pose, and lit

def round_hips(body, co, among):
    """Weights round the trunk. Below the waist cloth hangs from the hips and spans both thighs: it follows a thigh less than the skin does, and more evenly."""
    share, low = body.follow(co, among), ease(1.02, 0.90, co[:, 2])
    mine = np.flatnonzero(low > 0)
    if len(mine):
        wide = body.follow(co[mine], among & (body.co[:, 2] > 0.70) & (body.co[:, 2] < 1.15), 0.055, 1500)
        legs = [body.bones.index(s + 'UpLeg') for s in ('Left', 'Right')]
        kept = wide[:, legs] * 0.62
        wide[:, body.bones.index('Hips')] += (wide[:, legs] - kept).sum(1)
        wide[:, legs] = kept
        share[mine] = share[mine] * (1 - low[mine, None]) + wide * low[mine, None]
    return share


def carry(body, part):
    names = body.bones
    chain = body.share('Arm', 'Hand')
    hidden = body.head < 0.5
    if part.carrier == 'arm':
        among = (body.share('Arm') - body.share('XX') > 0.3) | (body.share('Hand') > 0.3)
    elif part.carrier in ('leg', 'foot'):
        among = chain < 0.2
    else:
        among = (chain < 0.55) & hidden
    side = part.co[:, 0]
    share = np.zeros((len(part.co), len(names)))
    if part.carrier in ('arm', 'leg', 'foot'):                         # a limb's cloth never asks the other limb
        for s in (1, -1):
            mine = (side * s >= 0) if part.carrier != 'leg' else (side * s >= 0)
            if mine.any():
                far = part.co[mine]
                pick = among & (body.co[:, 0] * s > (-0.004 if part.carrier == 'leg' else 0))
                share[mine] = body.follow(far, pick)
        if part.carrier == 'leg':                                      # at the waist it moves as the jacket over it does
            trunk_ = round_hips(body, part.co, (chain < 0.55) & hidden)
            up = ease(0.58, 0.785, part.co[:, 2])[:, None]
            share = share * (1 - up) + trunk_ * up
    else:
        share = round_hips(body, part.co, among)
    at = {n: i for i, n in enumerate(names)}
    for s in ('Left', 'Right'):
        hand = [i for n, i in at.items() if n.startswith(s + 'Hand')]
        share[:, at[s + 'ForeArm']] += share[:, hand].sum(1)
        share[:, hand] = 0
        if part.carrier == 'leg':                                      # trousers hang from the shin
            for n in ('Foot', 'ToeBase'):
                share[:, at[s + 'Leg']] += share[:, at[s + n]]
                share[:, at[s + n]] = 0
    share[:, at['Neck']] += share[:, at['Head']]
    share[:, at['Head']] = 0
    keep = np.argsort(-share, 1)[:, :4]
    w = np.take_along_axis(share, keep, 1)
    w /= w.sum(1, keepdims=True)
    out = np.zeros_like(share)
    np.put_along_axis(out, keep, w, 1)
    return out


def sky(points, normal, tris, folder, reach=0.45, rays=64):
    i = np.arange(rays * 2) + 0.5
    phi, theta = np.arccos(1 - 2 * i / (rays * 2)), np.pi * (1 + 5 ** 0.5) * i
    ways = np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]
    work = os.path.join(folder, 'sky')
    os.makedirs(work, exist_ok=True)
    for name, v in (('tris', tris), ('points', points), ('normals', normal), ('directions', ways)):
        np.asarray(v, np.float32).tofile(os.path.join(work, name))
    with open(os.path.join(work, 'args.json'), 'w') as f:
        json.dump({'reach': reach, 'lift': 0.0012}, f)
    subprocess.run(['node', os.path.join(HERE, '..', '..', 'generator', 'tools', 'open-sky.mjs'), work], check=True)
    v = np.fromfile(os.path.join(work, 'sky'), np.float32).reshape(-1, 4).astype(float)
    return v[:, 0], v[:, 1:]


def beside(points, parts, deep=0.55, reach=0.007):
    """The shade that a sheet on top lays on the cloth along its edge, by distance alone, so that it is as even as the edge."""
    spots = []
    for p in parts:
        a, b, c = (p.co[p.tri[:, k]] for k in range(3))
        spots += [a * i / 6 + b * j / 6 + c * (6 - i - j) / 6 for i in range(7) for j in range(7 - i)]
    far = cKDTree(np.concatenate(spots)).query(points)[0]
    return 1 - deep * np.exp(-np.maximum(far - 0.003, 0) / reach)


def make(body):
    J, S, outline = solids(body)
    neck = Neck(body)
    fold = fold_line(neck, J)
    return [shell(J, neck, fold), lapel(J, 1), lapel(J, -1), collar(neck, J, fold), *sleeves(body), *details(J), *shirt(S, J, neck), *tie(S, neck), *trousers(body, outline), *shoes(body)], neck


def covered(body, neck):
    """The skin that lies under the clothes: all but the head, the neck over the shirt's band, and the hands."""
    seen = (body.co - neck.c) @ neck.n > 0.016 
    seen &= (body.co[:, 2] > 1.48) & (np.abs(body.co[:, 0]) < 0.125)
    for s in ('Left', 'Right'):
        w, e = body.joint[s + 'Hand'], body.joint[s + 'ForeArm']
        way = (w - e) / np.linalg.norm(w - e)
        seen |= (body.share(s + 'Arm', s + 'ForeArm', s + 'Hand') > 0.5) & ((body.co - w) @ way > -0.040)
    return ~seen


def main(path, out):
    os.makedirs(out, exist_ok=True)
    body = Body(path)
    parts, neck = make(body)
    co = np.concatenate([p.co for p in parts])
    start = np.r_[0, np.cumsum([len(p.co) for p in parts])]
    tri = np.concatenate([p.tri + a for p, a in zip(parts, start)])
    share = np.concatenate([carry(body, p) for p in parts])
    hidden = covered(body, neck)
    n = np.concatenate([normals(p.co, p.tri) for p in parts])
    bare = body.tri[~hidden[body.tri].all(1)]
    # What is sewn on or lies on top does not shade the cloth right under it: at the points' spacing that shade would come out beside the edge as blotches. The shadow map draws it.
    top = np.concatenate([np.full(len(p.tri), p.name in OVER) for p in parts])
    under = np.concatenate([np.full(len(p.co), p.name in UNDER) for p in parts])
    value, way = np.empty(len(co)), np.empty((len(co), 3))
    front = np.concatenate([np.full(len(p.co), p.name in ('front', 'leg')) for p in parts])
    tied = np.concatenate([np.full(len(p.tri), p.name in TIED) for p in parts])
    for mine, solid in ((~under & ~front, tri), (under, tri[~top]), (front, tri[~tied])):
        value[mine], way[mine] = sky(co[mine], n[mine], np.concatenate([co[solid].ravel(), body.co[bare].ravel()]), out)
    # Neighbours share their light a little, so that no triangle's edge shows in it.
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
    count = np.maximum(np.bincount(e.ravel(), minlength=len(co)), 1)
    for _ in range(3):
        for v in (value, *way.T):
            t = np.bincount(e[:, 0], v[e[:, 1]], len(co)) + np.bincount(e[:, 1], v[e[:, 0]], len(co))
            v[:] = v * 0.5 + t / count * 0.5
    edge = np.ones(len(co))
    edge[:start[1]] = beside(co[:start[1]], [p for p in parts if p.name in ('lapel', 'collar', 'flap')])
    turn = np.einsum('ij,jkl->ikl', share, body.turns[:, :3, :3])
    way = np.einsum('ikl,il->ik', turn, way)
    posed = body.pose(co, share)
    n = np.concatenate([normals(posed[a:b], p.tri) for p, a, b in zip(parts, start, start[1:])])
    uv = np.concatenate([np.c_[np.mod(p.uv[:, 0] - p.uv[:, 0].min(), 9.0) + 0.2 + 10 * p.slot, p.uv[:, 1] - p.uv[:, 1].min() + 0.2] for p in parts])
    gl = lambda v: np.c_[v[:, 0], v[:, 2], -v[:, 1]]
    np.savez(os.path.join(out, 'fitting.npz'), co=co, tri=tri, start=start)
    data = {'co': gl(posed), 'normal': gl(n), 'uv': uv, 'way': gl(way), 'sky': value, 'edge': edge, 'share': share, 'skin': gl(body.posed)}
    with open(os.path.join(out, 'suit.bin'), 'wb') as f:
        for v in data.values():
            f.write(np.asarray(v, np.float32).tobytes())
        f.write(tri.astype(np.uint32).tobytes())
        f.write(hidden.astype(np.uint8).tobytes())
    with open(os.path.join(out, 'suit.json'), 'w') as f:
        json.dump({'points': len(co), 'triangles': len(tri), 'skin': len(body.co), 'bones': body.bones, 'parts': [{'name': p.name, 'slot': p.slot, 'from': int(a), 'lining': int(a) + (len(p.co) if p.whole is None else p.whole), 'to': int(b)} for p, a, b in zip(parts, start, start[1:])]}, f)
    sizes = {}
    for p in parts:
        sizes[p.name] = sizes.get(p.name, 0) + len(p.tri)
    print(len(co), 'points', len(tri), 'triangles', sizes)


if __name__ == '__main__':
    main(*sys.argv[1:3])

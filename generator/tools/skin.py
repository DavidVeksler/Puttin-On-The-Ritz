"""Stage 4 of the hero humans: the skin maps of each character and the small maps they share.

  python tools/skin.py [--only lookout] [--shared]
Reads <id>-fine.npz (human_build.py) and the CC0 MakeHuman skins; writes PNG into cache/humans/maps and KTX2 into out/public/textures/humans.

Per character, one 3072 x 2048 atlas (body left, head right):
  <id>-color    albedo without light: the photographed skin moved to the character's tone, with blood, melanin and sun laid on by place on the body
  <id>-normal   tangent normal of the medium detail (creases, knuckle folds, lip lines, coarse pores), from a height in millimetres
  <id>-mask     half size: r roughness, g specular occlusion of pits and folds, b blood under the skin (scatter strength), a nail
Shared: skin-micro (a 24 mm tile of pores and fine lines: normal xy, height), iris (iris fibres and scleral veins), strands (hair card alpha and depth).
"""
import functools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
WORK = os.path.join(ROOT, 'cache', 'humans')
MAPS = os.path.join(WORK, 'maps')
OUT = os.path.join(ROOT, 'out', 'public', 'textures', 'humans')
SKINS = os.path.join(ROOT, 'cache', 'blender-user', 'extensions', '.user', 'user_default', 'mpfb', 'data', 'skins')
MASKS = os.path.join(ROOT, 'cache', 'mpfb-src', 'mpfb2-2.0.17', 'src', 'mpfb', 'data', 'textures')
SPEC = json.load(open(os.path.join(ROOT, 'assets', 'human-characters.json'), encoding='utf-8'))['characters']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adults  # noqa: E402

# The same numbers as ATLAS in blender/human_build.py: x, width, u0, u1, v0, v1.
W, H = 3072, 2048
# The brow arcs of blender/human_face.py BROW: outwards, up and half height from the eye, metres on the sculpt.
BROW = {
    'male': ((-0.0185, 0.0160, 0.0040), (-0.010, 0.0186, 0.0056), (0.002, 0.0210, 0.0054), (0.013, 0.0216, 0.0044), (0.021, 0.0190, 0.0037), (0.027, 0.0158, 0.0028)),
    'female': ((-0.0165, 0.0190, 0.0028), (-0.008, 0.0218, 0.0034), (0.003, 0.0248, 0.0031), (0.013, 0.0256, 0.0025), (0.021, 0.0228, 0.0025), (0.0265, 0.0188, 0.0021)),
}
TILES = {'body': (0, 2048, 0.0, 0.78, 0.0, 1.0), 'head': (2048, 1024, 0.636, 1.0, 0.145, 0.825)}


def linear(c):
    c = np.asarray(c, np.float32)
    return np.where(c < 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c < 0.0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)


def tone(hex_value):
    return linear([int(hex_value[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def to_atlas(image, interpolation=cv2.INTER_CUBIC):
    """Resample an image in MakeHuman's UV layout into the atlas."""
    h, w = image.shape[:2]
    out = np.zeros((H, W, *image.shape[2:]), np.float32)
    for x, width, u0, u1, v0, v1 in TILES.values():
        u = u0 + (np.arange(width) + 0.5) / width * (u1 - u0)
        v = v1 - (np.arange(H) + 0.5) / H * (v1 - v0)
        mx, my = np.meshgrid(u * w - 0.5, (1 - v) * h - 0.5)
        out[:, x:x + width] = cv2.remap(image.astype(np.float32), mx.astype(np.float32), my.astype(np.float32), interpolation, borderMode=cv2.BORDER_REPLICATE)
    return out


def atlas_uv(uv, head):
    out = np.empty_like(uv)
    for kind, mask in (('body', ~head), ('head', head)):
        x, w, u0, u1, v0, v1 = TILES[kind]
        out[mask, :, 0] = x + (uv[mask, :, 0] - u0) / (u1 - u0) * w
        out[mask, :, 1] = (1 - (uv[mask, :, 1] - v0) / (v1 - v0)) * H
    return out


def rasterise(fine, values):
    """Per-texel interpolation of vertex values over the atlas, and the coverage."""
    uv = atlas_uv(fine['uv'], fine['head'])
    tri = fine['tri']
    stack = np.concatenate([np.asarray(v, np.float32).reshape(len(v), -1) for v in values], axis=1)
    out = np.zeros((H, W, stack.shape[1]), np.float32)
    cover = np.zeros((H, W), bool)
    for t in range(len(tri)):
        p = uv[t] - 0.5
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
        if x1 < x0 or y1 < y0:
            continue
        a, b, c = p
        d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(d) < 1e-9:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        w1 = ((gx - a[0]) * (c[1] - a[1]) - (gy - a[1]) * (c[0] - a[0])) / d
        w2 = ((b[0] - a[0]) * (gy - a[1]) - (b[1] - a[1]) * (gx - a[0])) / d
        inside = (w1 >= -0.02) & (w2 >= -0.02) & (w1 + w2 <= 1.02)
        if not inside.any():
            continue
        i, j, k = tri[t]
        ys, xs = gy[inside], gx[inside]
        w1, w2 = w1[inside, None], w2[inside, None]
        out[ys, xs] = stack[i] * (1 - w1 - w2) + stack[j] * w1 + stack[k] * w2
        cover[ys, xs] = True
    return out, cover


def pad(image, cover):
    """Fill everything outside the islands from the nearest covered texel, so filtering never reads the gap."""
    _d, label = cv2.distanceTransformWithLabels((~cover).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(cover)
    source = np.zeros(label.max() + 1, int)
    source[label[ys, xs]] = np.arange(len(ys))
    at = source[label]
    return image[ys[at], xs[at]]


def by_rows(point):
    """Runs a function of each texel's place in eight strips side by side: the same numbers, in a third of the time."""
    @functools.wraps(point)
    def split(p, *args):
        with ThreadPoolExecutor(8) as pool:
            return np.concatenate(list(pool.map(lambda strip: point(strip, *args), np.array_split(p, 8))))
    return split


@by_rows
def noise3(p, cell, seed):
    """Smooth value noise in -1..1 at 3D points with the given cell size (metres): seams of the UV map do not show in it."""
    rng = np.random.default_rng(seed)
    grid = rng.uniform(-1, 1, (64, 64, 64)).astype(np.float32)
    q = (p / cell + 1000.37).reshape(-1, 3).T
    return map_coordinates(grid, q % 64, order=1, mode='grid-wrap').reshape(p.shape[:-1])


def fbm(p, cell, seed, octaves=3):
    total, gain = 0, 1.0
    for k in range(octaves):
        total = total + gain * noise3(p, cell / 2 ** k, seed + k)
        gain *= 0.55
    return total / 1.5


@by_rows
def spots(p, density_cell, radius, seed, chance):
    """Round marks scattered on the skin: freckles and moles. One candidate per cell, 1 in the middle fading to 0."""
    q = p / density_cell + 500.0
    base = np.floor(q).astype(np.int64)
    best = np.zeros(p.shape[:-1], np.float32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = base + np.array([dx, dy, dz])
                h = (c[..., 0] * 73856093 ^ c[..., 1] * 19349663 ^ c[..., 2] * 83492791 ^ seed * 2654435761) & 0xFFFFFFFF
                r = [((h * (2 * k + 3) * 40503 + k * 12345) % 65536) / 65536 for k in range(5)]
                centre = c + np.stack(r[:3], -1)
                d = np.linalg.norm(q - centre, axis=-1) * density_cell
                size = radius * (0.5 + r[3])
                best = np.maximum(best, np.where(r[4] < chance, 1 - ramp(d, size * 0.45, size), 0))
    return best.astype(np.float32)


@by_rows
def speckles(p, density_cell, radius, seed, chance):
    """Freckles: like `spots`, but no two alike. Each has its own size (a third to one and a half of `radius`), its own depth (0.25 to 1) and an edge that wanders and fades."""
    q = p / density_cell + 500.0
    base = np.floor(q).astype(np.int64)
    ragged = 1 + 0.45 * noise3(p, radius * 1.1, seed + 9)
    best = np.zeros(p.shape[:-1], np.float32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = base + np.array([dx, dy, dz])
                h = (c[..., 0] * 73856093 ^ c[..., 1] * 19349663 ^ c[..., 2] * 83492791 ^ seed * 2654435761) & 0xFFFFFFFF
                r = [((h * (2 * k + 3) * 40503 + k * 12345) % 65536) / 65536 for k in range(6)]
                d = np.linalg.norm(q - c - np.stack(r[:3], -1), axis=-1) * density_cell * ragged
                size = radius * (0.35 + 1.15 * r[3] ** 1.6)
                best = np.maximum(best, np.where(r[4] < chance, (0.25 + 0.75 * r[5]) * (1 - ramp(d, size * 0.25, size)), 0))
    return best.astype(np.float32)


def near(p, centre, radius):
    return np.exp(-((p - np.asarray(centre, np.float32)) ** 2).sum(-1) / radius ** 2)


def shave(source, p, hair, cover, joints, eyes, s):
    """Take the photographed subject's own hair out: round the hairline and below the belly, where skin is much darker than its surroundings, fill from the skin beside it."""
    lum = gaussian_filter(source.mean(-1), 2.0)
    bare = cover & (hair < -0.05)
    hips = joints['Hips']
    groin = near(p, hips + np.array([0, -0.06, -0.09]) * s, 0.10 * s) > 0.35
    ear = np.zeros_like(cover)
    for sx in (-1, 1):
        middle = (eyes[0] + eyes[1]) / 2 + np.array([sx * 0.086, 0.094, -0.010]) * s
        ear |= (((p - middle) / (np.array([0.014, 0.022, 0.036]) * s)) ** 2).sum(-1) < 1
    zone = ((hair > -0.060) & (p[..., 2] > joints['Neck'][2]) & ~ear) | groin
    level = np.zeros_like(lum)
    level[:, 2048:] = np.median(lum[:, 2048:][bare[:, 2048:]])
    level[:, :2048] = np.median(lum[:, :2048][bare[:, :2048]])
    dark = zone & (lum < level * np.where(groin, 0.97, 0.86))
    dark = cv2.dilate(dark.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    dark &= zone
    if not dark.any():
        return source
    filled = pad(np.stack([gaussian_filter(source[..., k], 6) for k in range(3)], -1), cover & ~dark)
    filled = np.stack([gaussian_filter(filled[..., k], 12) for k in range(3)], -1)
    w = gaussian_filter(dark.astype(np.float32), 4)[..., None]
    w = np.maximum(w, dark[..., None])
    grain = 1 + 0.06 * fbm(p, 0.003, 301)[..., None]
    print(f'  shaved {dark.mean() * 100:.1f}% of the atlas')
    return source * (1 - w) + filled * grain * w


def heal(image, fine):
    """Take out the step in tone where two islands of the UV map meet on the body: each side moves towards the mean at the seam, less and less away from it."""
    tri, uv = fine['tri'], atlas_uv(fine['uv'], fine['head'])
    corner = np.round(uv.reshape(-1, 2), 2)
    keys, split = np.unique(np.c_[tri.ravel(), corner], axis=0, return_inverse=True)      # a vertex once per island it lies in
    split = split.ravel()
    owner, at = keys[:, 0].astype(int), np.clip(keys[:, 1:] - 0.5, 0, [W - 1, H - 1])
    sampled = np.stack([map_coordinates(image[..., k], [at[:, 1], at[:, 0]], order=1) for k in range(3)], -1)
    value = np.log(np.maximum(sampled, 1e-3))
    count = np.bincount(owner)
    mean = np.stack([np.bincount(owner, value[:, k]) for k in range(3)], -1) / np.maximum(count, 1)[:, None]
    seam = count[owner] > 1
    fixed = (mean[owner] - value) * seam[:, None]
    t = split.reshape(-1, 3)
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    n = len(keys)
    degree = np.maximum(np.bincount(e.ravel(), minlength=n), 1)[:, None]
    move = fixed.copy()
    for _ in range(90):
        total = np.stack([np.bincount(e[:, 0], move[e[:, 1], k], n) + np.bincount(e[:, 1], move[e[:, 0], k], n) for k in range(3)], -1)
        move = np.where(seam[:, None], fixed, total / degree * 0.985)
    flat = dict(fine)
    flat['tri'] = t
    field, cover = rasterise(flat, [move])
    return image * np.exp(gaussian_filter(pad(field, cover), (1, 1, 0)))


def picture_face(name, p, hair, lips, cover, eyes, s, own_ear=None):
    """A picture face's colour in the atlas and how far to trust it, 0 to 1. Where no picture saw the skin, inside the lips, at the
    hairline and round the ears, where a portrait's hair and shadow end up in the skin, the character's own photograph stays."""
    folder = os.path.join(ROOT, 'assets', 'human-faces', name)
    box = json.load(open(os.path.join(folder, 'source.json'), encoding='utf-8'))
    (y0, y1, x0, x1), (w, h) = box['color_box'], box['color_map']
    crop = cv2.imread(os.path.join(folder, 'color.webp'))[..., ::-1] / 255.0
    seen = cv2.resize(cv2.imread(os.path.join(folder, 'sure.webp'), 0), (x1 - x0, y1 - y0)) / 255.0
    x, width, u0, u1, v0, v1 = TILES['head']
    u, v = u0 + (np.arange(width) + 0.5) / width * (u1 - u0), v1 - (np.arange(H) + 0.5) / H * (v1 - v0)
    mx, my = np.meshgrid((u * w - 0.5 - x0).astype(np.float32), ((1 - v) * h - 0.5 - y0).astype(np.float32))
    color, trust = np.full((H, W, 3), 0.5, np.float32), np.zeros((H, W), np.float32)
    # 1.4 texels of the source to one of the atlas each way: a little blur first, or the pores turn into noise
    soft = cv2.GaussianBlur(linear(crop).astype(np.float32), (0, 0), 0.55)
    color[:, x:] = cv2.remap(soft, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    trust[:, x:] = cv2.remap(seen.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    # Well inside what was seen: it fades over 12 mm at the outer edge, and over 2 mm at the holes inside it (the eyes, the nostrils, the line where the lips meet).
    sure = (trust > 0.8).astype(np.uint8)
    outline = cv2.drawContours(np.zeros_like(sure), cv2.findContours(sure, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, cv2.FILLED)
    trust = ramp(cv2.distanceTransform(outline, cv2.DIST_L2, 5), 4, 44) * ramp(cv2.distanceTransform(sure, cv2.DIST_L2, 5), 4, 11)
    middle = (eyes[0] + eyes[1]) / 2
    for sx in (-1, 1):
        at = middle + np.array([sx * 0.079, 0.085, -0.030]) * s if own_ear is None else np.array([middle[0] + sx * own_ear[0], own_ear[1], own_ear[2]])
        ear = (p - at) / s
        trust = trust * ramp(np.sqrt(((ear / np.array([0.030, 0.040, 0.046])) ** 2).sum(-1)), 0.8, 1.35)
    trust = trust * ramp(-hair, 0.002, 0.016)
    return np.maximum(color, 1e-4), np.where(cover, gaussian_filter(trust, 1.5), 0)[..., None]


def character(cid):
    spec = SPEC[cid]
    look = spec['skin']
    fine = {k: v for k, v in np.load(os.path.join(WORK, f'{cid}-fine.npz')).items()}
    s = float(fine['scale'])
    joints = dict(zip([str(n) for n in fine['joint_names']], fine['joint_head']))
    raster, cover = rasterise(fine, [fine['co'], fine['normal'], fine['hair'][:, None]])
    raster = pad(raster, cover)
    p, normal, hair = raster[..., :3], raster[..., 3:6], raster[..., 6]
    # Size of a texel on the skin, metres per pixel along x and y of the atlas.
    mx = np.linalg.norm(np.gradient(p, axis=1), axis=-1)
    my = np.linalg.norm(np.gradient(p, axis=0), axis=-1)
    for m in (mx, my):
        m[:] = cv2.medianBlur(np.clip(m, 1e-5, 2e-3).astype(np.float32), 5)
    mx, my = gaussian_filter(mx, 4), gaussian_filter(my, 4)

    adults.check(cid, spec)
    folder = os.path.join(SKINS, look['source'])
    file = next(f for f in os.listdir(folder) if f.endswith('.png'))
    photo = linear(cv2.imread(os.path.join(folder, file))[..., ::-1] / 255.0)
    source = np.maximum(to_atlas(photo), 1e-4)
    source = shave(source, p, hair, cover, joints, (fine['eye_L'], fine['eye_R']), s)

    def region(name):
        return np.clip(to_atlas(cv2.imread(os.path.join(MASKS, f'mpfb_{name}.jpg'))[..., 0] / 255.0, cv2.INTER_LINEAR), 0, 1)
    lips, finger_nail, toe_nail, lids = region('lips'), region('fingernails'), region('toenails'), region('eyelids')
    nail = np.clip(finger_nail + toe_nail, 0, 1)
    face, own = (None, 0.0)
    if SPEC[cid].get('face'):
        face, own = picture_face(SPEC[cid]['face'], p, hair, lips, cover, (fine['eye_L'], fine['eye_R']), s, fine.get('ear'))

    # ---- albedo: tone of the character times the photograph's own variation
    skin_only = cover & (hair < -0.01) & (lips < 0.05)
    face_zone = np.zeros((H, W), bool)
    face_zone[:, 2048:] = True
    base = source.copy()
    for zone in (face_zone, ~face_zone):
        base[zone] /= np.median(source[zone & skin_only], axis=0)
    if face is not None:
        # Both are a variation round their own middle tone, so they meet without a step; the relief below is taken from what is on the skin in the end.
        middle_tone = np.median(face[(own[..., 0] > 0.9) & skin_only], axis=0)
        # The picture says where this person is darker, redder or paler, over about 5 mm; finer than that it holds more hair, highlight and guesswork than skin, so
        # three quarters of the pores and lines are the photograph's. Lips keep the picture's own.
        coarse_of = lambda image: np.stack([gaussian_filter(np.log(np.maximum(image[..., k], 1e-4)), 16) for k in range(3)], -1)
        ours, theirs = np.log(np.maximum(base, 1e-4)), np.log(face / middle_tone)
        wide, own_wide = coarse_of(base), coarse_of(face / middle_tone)
        # So do the lids and what lies under the brows: the photograph's subject had other brows, taken out by hand there.
        socket = np.maximum(near(p, fine['eye_L'] + np.array([0, 0, 0.012]) * s, 0.024 * s), near(p, fine['eye_R'] + np.array([0, 0, 0.012]) * s, 0.024 * s))
        fine_share = own * np.maximum(np.maximum(0.25, 0.85 * ramp(lips, 0.2, 0.7)), 0.95 * ramp(socket, 0.25, 0.6))[..., None]
        # grey-blue where the light was taken out too well: colour differences count for half, light and dark in full
        level = own_wide.mean(-1, keepdims=True)
        own_wide = level + (own_wide - level) * np.maximum(0.5, ramp(lips, 0.2, 0.7))[..., None]
        # Of the photograph's subject only the relief of the skin is wanted here, not his colour: one of them had red patches beside the nose.
        # Nor in the gap the picture leaves between the nose and the inner corner of the eye: there the colour is taken from the picture round it.
        gap = near(p, (fine['eye_L'] + fine['eye_R']) / 2 + np.array([0, -0.030, -0.028]) * s, 0.036 * s)
        gap = (np.clip(gap * 2.2, 0, 1) * (1 - ramp(lips, 0.05, 0.4)))[..., None] * (1 - own)
        known = np.maximum(gaussian_filter(own[..., 0], 40), 1e-3)
        filled = np.stack([gaussian_filter(own_wide[..., k] * own[..., 0], 40) / known for k in range(3)], -1)
        wide_was, wide = wide, wide * (1 - gap) + filled * gap
        pores = ours - wide_was
        grey = pores.mean(-1, keepdims=True)
        calm = own + gap
        pores = pores * (1 - calm) + grey * calm
        base = np.exp(wide * (1 - own) + own_wide * own + pores * (1 - fine_share) + (theirs - coarse_of(face / middle_tone)) * fine_share)
        source = np.maximum(base * np.median(source[face_zone & skin_only], axis=0), 1e-4) * face_zone[..., None] + source * ~face_zone[..., None]
        print('  face tone ' + ''.join(f'{int(round(v * 255)):02x}' for v in srgb(middle_tone)) + f", asked for {look['tone']}, the picture covers {(own[..., 0] > 0.5)[face_zone & cover].mean() * 100:.0f}% of the head")
    # Over the skin only: a blur that runs on into the empty map puts a wrong tone along every edge, 3 Delta E at the throat.
    skin_near = np.maximum(gaussian_filter(cover.astype(np.float32), 34), 1e-3)
    broad = np.stack([gaussian_filter(base[..., k] * cover, 34) / skin_near for k in range(3)], -1)
    broad = np.where(cover[..., None], broad, 1.0)
    detail = base / broad
    broad = heal(broad, fine)
    # The photographs carry a little light and some blotches: keep part of the broad variation and all of the fine one.
    keep = look.get('broad', 0.55)
    if face is not None:                                                      # half as much round the throat, where head and body meet
        keep = keep * (1 - 0.5 * np.clip(1.6 * near(p, joints['Neck'], 0.13 * s), 0, 1))[..., None]
    broad *= np.minimum(1, look.get('palm', 1.7) / np.maximum(broad.mean(-1, keepdims=True), 1e-3))
    pale = np.clip(broad.mean(-1, keepdims=True), 0.35, 2.6)                   # palms, soles and lips differ for a reason
    palm = ramp(pale[..., 0], 1.35, 1.8)[..., None]
    broad = broad ** (keep + (1 - keep) * palm)
    for side in ('Left', 'Right'):                                            # the subjects' knees were chafed
        w = 0.75 * near(p, joints[side + 'Leg'] + np.array([0, -0.035, 0]), 0.085 * s)[..., None]
        broad = broad ** (1 - w)
        grey = detail.mean(-1, keepdims=True)
        detail = detail * (1 - w) + grey ** 0.6 * w
    target = tone(look['tone'])
    under_hair = ramp(hair, -0.004, 0.004)
    detail = np.clip(detail, 0.45, 1.8) ** look.get('contrast', 1.15)
    detail = detail * (1 - under_hair[..., None]) + under_hair[..., None]
    broad = broad * (1 - under_hair[..., None]) + under_hair[..., None]
    albedo = target * broad * detail
    plain = albedo.copy()

    eyes = (fine['eye_L'], fine['eye_R'])
    middle = (eyes[0] + eyes[1]) / 2
    nose_tip = middle + np.array([0, -0.046, -0.040]) * s
    blood = 0.30 * near(p, nose_tip, 0.017 * s)
    for sx, eye in ((1, eyes[0]), (-1, eyes[1])):
        blood += 0.26 * near(p, eye + np.array([sx * 0.012, -0.012, -0.036]) * s, 0.026 * s)                   # cheeks
        blood += 0.5 * near(p, middle + np.array([sx * 0.083, 0.094, -0.012]) * s, 0.030 * s)                  # ears
        blood += 0.22 * near(p, eye + np.array([0, -0.014, -0.008]) * s, 0.010 * s)                            # lower lids
    folds = np.zeros((H, W), np.float32)
    for side in ('Left', 'Right'):
        for bone, r, k in (('ForeArm', 0.045, 0.35), ('Leg', 0.07, look.get('knee', 0.38))):
            folds += k * near(p, joints[side + bone] + np.array([0, 0.02 if bone == 'ForeArm' else -0.035, 0]), r) * 0.55
        for finger in ('Index', 'Middle', 'Ring', 'Pinky', 'Thumb'):
            for j in (1, 2, 3):
                folds += 0.40 * near(p, joints[f'{side}Hand{finger}{j}'], 0.010 * s) * ramp(1 - palm[..., 0], 0.2, 0.9)
            tip = joints[f'{side}Hand{finger}3'] * 2 - joints[f'{side}Hand{finger}2']
            blood += 0.35 * near(p, tip, 0.015 * s)
        toe = joints[side + 'ToeBase'] + np.array([0, -0.045, -0.005])
        blood += 0.28 * near(p, toe, 0.035) + 0.2 * near(p, joints[side + 'Foot'] + np.array([0, 0.045, -0.045]), 0.035)
    blood += 0.7 * folds
    blood = np.clip(blood, 0, 1)
    if face is not None:                                                      # the picture is flushed where this person is
        blood = blood * (1 - 0.8 * calm[..., 0])
    flush = look.get('flush', 1.0)
    albedo *= np.exp(-blood[..., None] * flush * np.array([0.05, 0.42, 0.34]))
    albedo *= np.exp(-np.clip(folds, 0, 1)[..., None] * look.get('knuckle', 0.25) * np.array([1.0, 1.15, 1.25]))

    # Melanin: sun on what faces the sky, uneven patches, freckles and a few moles.
    sun = ramp(normal[..., 2], -0.2, 0.9) * 0.5 + near(p, joints['Neck'] + np.array([0, -0.08, -0.05]), 0.16) * 0.5
    melanin = look.get('sun', 0.12) * sun + 0.055 * fbm(p, 0.045, 11) + 0.05 * fbm(p, 0.011, 23)
    tint = np.array([0.55, 1.0, 1.45])
    albedo *= np.exp(-melanin[..., None] * tint)
    hemoglobin = 0.05 * fbm(p, 0.02, 41) + 0.035 * fbm(p, 0.0045, 57)
    albedo *= np.exp(-hemoglobin[..., None] * np.array([0.15, 1.0, 0.8]))
    freckles = spots(p, 0.0075, 0.0011, 5, 0.5) * ramp(fbm(p, 0.03, 77), -0.3, 0.5) * (near(p, nose_tip + [0, 0.02, 0.01], 0.05 * s) + 0.45 * ramp(p[..., 2], joints['Spine2'][2], joints['Neck'][2]))
    moles = spots(p, 0.085, 0.0013, 9, 0.32)
    dots = np.clip(freckles * look.get('freckles', 0.0) + moles * 0.75, 0, 1)[..., None]
    albedo *= np.exp(-dots * np.array([0.5, 0.95, 1.3]))

    # The picture has this person's own blood, sun and freckles in it: only a third of ours goes on top.
    albedo = plain * (albedo / np.maximum(plain, 1e-6)) ** (1 - 0.67 * own)

    # Somebody who works in the sun: what the picture's five millimetres are too coarse for, and what the body has as well. `sunned`: red, freckles, worn (each about 0 to 1).
    if look.get('sunned'):
        sunned, at, up = look['sunned'], lambda x, y, z: middle + np.array([x, y, z]) * s, ramp(normal[..., 2], -0.1, 0.8)
        bare = 1 - under_hair
        patch = 0.75 + 0.45 * fbm(p, 0.014, 301) + 0.25 * fbm(p, 0.0045, 303)
        cheeks = sum(near(p, at(sx * 0.044, 0.004, -0.040), 0.021 * s) + 0.45 * near(p, at(sx * 0.054, 0.020, -0.052), 0.024 * s) for sx in (1, -1))
        nose = near(p, nose_tip + np.array([0, 0.004, 0.006]) * s, 0.016 * s) + 0.6 * near(p, at(0, -0.022, -0.020), 0.013 * s)
        ears = sum(near(p, at(sx * 0.080, 0.090, -0.012), 0.026 * s) for sx in (1, -1))
        chest = near(p, joints['Neck'] + np.array([0, -0.10, -0.085]) * s, 0.085 * s) * ramp(-normal[..., 1], 0, 0.6)
        shoulders = sum(near(p, joints[side + 'Arm'] + np.array([0, 0, 0.045]) * s, 0.085 * s) for side in ('Left', 'Right')) * up
        red = (0.95 * cheeks + 0.85 * nose + 0.5 * ears + 0.30 * near(p, at(0, -0.02, 0.055), 0.036 * s) + 0.25 * near(p, at(0, -0.01, -0.105), 0.016 * s)) * face_zone + 0.42 * chest + 0.50 * shoulders
        # Freckles are thickest over nose and cheeks, then on the shoulders and the chest, fewer down the outer arms, a handful on the shins; they come in drifts.
        face_dust = np.clip(1.15 * nose + 1.0 * cheeks + 0.45 * near(p, at(0, 0.0, 0.050), 0.050 * s) + 0.22, 0, 1.15) * ramp(0.052 * s - p[..., 1] + middle[1], 0, 0.045 * s)
        arms = np.zeros((H, W), np.float32)
        for side in ('Left', 'Right'):
            a, b, c = joints[side + 'Arm'], joints[side + 'ForeArm'], joints[side + 'Hand']
            for i, j, share in ((a, b, 0.75), (b, c, 0.6)):
                t = np.clip((p - i) @ (j - i) / ((j - i) @ (j - i)), 0, 1)
                off = p - i - t[..., None] * (j - i)
                arms = np.maximum(arms, share * ramp(0.095 * s - np.linalg.norm(off, axis=-1), 0, 0.045 * s) * ramp(np.abs(p[..., 0]), 0.75 * abs(joints[side + 'Arm'][0]), 1.35 * abs(joints[side + 'Arm'][0])) * ramp(up + 0.5 * ramp(normal[..., 1], -0.6, 0.6), 0.15, 1.0))
        shins = 0.25 * ramp(joints['LeftLeg'][2] - p[..., 2], 0, 0.05) * ramp(-normal[..., 1], 0.1, 0.8)
        back = 0.65 * ramp(p[..., 2], joints['Spine2'][2] - 0.02, joints['Neck'][2]) * ramp(normal[..., 1], 0.1, 0.8)
        dust = np.where(face_zone, face_dust, np.clip(0.95 * chest + 1.0 * shoulders + arms + shins + back, 0, 1)) * (0.35 + 0.65 * ramp(fbm(p, 0.020, 311), -0.5, 0.6))
        dust *= bare * (1 - palm[..., 0]) * (1 - ramp(lips, 0.05, 0.4)) * (1 - nail)
        marks = np.zeros((H, W), np.float32)
        for zone, wide in ((face_zone, 1.0), (~face_zone, 1.3)):
            use = zone & cover & (dust > 0.02)
            for cell, radius, seed, chance, depth in ((0.0021, 0.0008, 321, 0.72, 0.48), (0.0036, 0.0012, 331, 0.60, 0.68), (0.0085, 0.0018, 341, 0.35, 0.80)):
                marks[use] = np.maximum(marks[use], depth * speckles(p[use], cell * wide, radius * wide ** 0.6, seed, chance))
        marks = marks * np.clip(dust * 1.35, 0, 1)
        # Knees, elbows, knuckles, heels and toes: drier, rubbed pale on top, red round it, with grey-brown in the creases.
        rub, ruddy = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
        for side in ('Left', 'Right'):
            knee, elbow, heel, toe = joints[side + 'Leg'], joints[side + 'ForeArm'], joints[side + 'Foot'], joints[side + 'ToeBase']
            rub += 0.8 * near(p, knee + np.array([0, -0.055, 0.012]) * s, 0.026 * s) + 0.7 * near(p, elbow + np.array([0, 0.040, 0]) * s, 0.022 * s) + 0.4 * near(p, knee + np.array([0, -0.050, -0.055]) * s, 0.022 * s)
            ruddy += 0.85 * near(p, knee + np.array([0, -0.045, 0.004]) * s, 0.058 * s) + 0.7 * near(p, elbow + np.array([0, 0.030, 0]) * s, 0.040 * s)
            ruddy += 0.8 * near(p, heel + np.array([0, 0.050, -0.055]) * s, 0.034 * s) + 0.7 * near(p, toe + np.array([0, -0.045, -0.004]) * s, 0.042 * s) + 0.4 * near(p, heel + np.array([0, -0.01, -0.03]) * s, 0.05 * s)
            hand = joints[side + 'HandMiddle1']
            ruddy += 0.45 * near(p, hand, 0.055 * s)
            for finger in ('Index', 'Middle', 'Ring', 'Pinky'):
                ruddy += 0.45 * near(p, joints[f'{side}Hand{finger}1'], 0.012 * s) + 0.35 * near(p, joints[f'{side}Hand{finger}2'], 0.009 * s)
        rough_skin = np.clip(0.5 + 0.9 * fbm(p, 0.0035, 351), 0, 1)
        red = (np.clip(red, 0, 1.3) * sunned.get('red', 0) + np.clip(ruddy, 0, 1.2) * 0.7 * sunned.get('worn', 0)) * np.clip(patch, 0.25, 1.5) * bare
        # Years of weather on what the suit leaves bare: the limbs, shoulders and chest are a shade browner than the face, which she shades and creams.
        tan = np.clip(0.55 * arms / 0.75 + 0.35 * chest + 0.45 * shoulders + 0.30 * ramp(joints['Hips'][2] - p[..., 2], 0, 0.10) + 0.25 * back, 0, 0.75)
        tan = gaussian_filter(tan * cover, 12) / np.maximum(gaussian_filter(cover.astype(np.float32), 12), 0.2) * ~face_zone * (1 - palm[..., 0]) * (1 - nail)
        albedo *= np.exp(-tan[..., None] * sunned.get('tan', 0) * np.array([0.30, 0.55, 0.80]))
        albedo *= np.exp(-red[..., None] * np.array([0.035, 0.40, 0.33]))
        albedo *= np.exp(-marks[..., None] * sunned.get('freckles', 0) * np.array([0.42, 0.86, 1.15]))
        rub = np.clip(rub, 0, 1) * rough_skin * sunned.get('worn', 0)
        albedo = albedo * (1 - 0.30 * rub[..., None]) + np.array([0.60, 0.47, 0.39]) * 0.30 * rub[..., None]

    if face is not None:
        # Along the jaw the picture gives way to the photograph, and its own outermost skin saw the light from the side: a pale stripe from ear to chin. The broad tone there is drawn from
        # the cheek and the throat on either side.
        rim = np.clip(gaussian_filter(own[..., 0], 40), 0, 1)
        rim = np.clip(5 * rim * (1 - rim), 0, 1) * ramp(middle[2] - 0.022 * s - p[..., 2], 0, 0.018 * s) * ramp(np.linalg.norm(p - middle - np.array([0, -0.030, -0.066]) * s, axis=-1), 0.034 * s, 0.050 * s)
        for sx in (-1, 1):
            at = middle + np.array([sx * 0.079, 0.085, -0.030]) * s if 'ear' not in fine else np.array([middle[0] + sx * fine['ear'][0], fine['ear'][1], fine['ear'][2]])
            rim *= ramp(np.linalg.norm((p - at) / np.array([1, 1, 1.5]), axis=-1), 0.018 * s, 0.032 * s)
        valid = (cover & (hair < -0.004) & (lips < 0.05) & face_zone).astype(np.float32)
        tones = np.log(np.maximum(albedo, 1e-4))
        def smooth(weight, reach):
            total = np.maximum(gaussian_filter(weight, reach), 1e-4)
            return np.stack([gaussian_filter(tones[..., k] * weight, reach) / total for k in range(3)], -1)
        wanted, there = smooth(valid * (1 - 0.97 * rim), 75), smooth(valid, 14)
        albedo = albedo * np.exp((wanted - there) * (rim * valid)[..., None])

    lip = ramp(gaussian_filter(lips, 1.2), 0.25, 0.8)[..., None]
    lip_tone = tone(look['lips']) * np.clip(detail, 0.7, 1.35)
    painted = lip * 0.8 * (1 - 0.4 * own)
    albedo = albedo * (1 - painted) + lip_tone * painted
    nail_w = ramp(gaussian_filter(nail, 1.0), 0.3, 0.8)[..., None]
    albedo = albedo * (1 - nail_w) + tone(look['nails']) * (0.94 + 0.06 * detail) * nail_w
    # What is left of a step between islands after the fine detail is back.
    soft = np.stack([gaussian_filter(pad(albedo, cover)[..., k], 7) for k in range(3)], -1)
    albedo = albedo * heal(soft, fine) / np.maximum(soft, 1e-4)
    ball = float(fine['eye_radius']) if 'eye_radius' in fine else 0.0121 * s
    edge = ramp(np.minimum(np.linalg.norm(p - eyes[0], axis=-1), np.linalg.norm(p - eyes[1], axis=-1)), ball + 0.0021 * s, ball + 0.0007 * s)
    albedo = albedo * (1 - 0.65 * edge[..., None]) + tone(look['rim']) * 0.65 * edge[..., None]

    # The shadow of the brows' roots and fine hairs: what is left of a brow when its hairs are too thin to draw.
    q = (p - middle) / s
    brow = np.zeros((H, W), np.float32)
    for sx, eye, key in ((1, eyes[0], 'brow_L'), (-1, eyes[1], 'brow_R')):
        arc = np.array(fine[key] if key in fine else BROW[SPEC[cid]['base']])
        side = (p[..., 0] - eye[0]) * sx / s
        height_ = np.interp(side, arc[:, 0], arc[:, 1])
        half = np.interp(side, arc[:, 0], arc[:, 2])
        up = q[..., 2] if key not in fine else (p[..., 2] - eye[2]) / s
        brow += np.exp(-((up - height_) / (half * 0.85)) ** 2) * ramp(side, arc[0, 0] - 0.003, arc[0, 0] + 0.004) * ramp(arc[-1, 0] + 0.002 - side, 0, 0.006) * (q[..., 1] < 0.05) * face_zone * (q[..., 0] * sx > 0)
    if look.get('sunned'):                                                   # hardly any shade under the inner ends, and none that is even
        brow = brow * (0.35 + 0.65 * ramp(np.abs(p[..., 0] - middle[0]) / s, 0.012, 0.030)) * np.clip(0.8 + 0.7 * fbm(p, 0.0028, 403), 0.2, 1.3)
    albedo = albedo * np.exp(-(brow * look.get('brow', 0.75) * (0.8 + 0.4 * fbm(p, 0.0012, 401)))[..., None] * np.array([1.0, 1.05, 1.1]))

    # Hair roots and stubble are in the skin, not on it.
    scalp = ramp(hair + 0.0035 * fbm(p, 0.0025, 411), -0.001, 0.009)
    if look.get('hairline'):                                                 # drawn back, the hairline lies open: the roots thin out into the skin over this many metres
        scalp = 0.85 * ramp(hair + 0.004 * fbm(p, 0.0025, 411), 0.0, look['hairline'])
    if look.get('sunned'):
        # No cap: the edge wanders by some millimetres, draws back before the ear, and thins out root by root over about 25 mm.
        temple = np.stack([np.abs(p[..., 0] - middle[0]), p[..., 1] - middle[1], p[..., 2] - middle[2]], -1) - np.array([0.078, 0.056, -0.012]) * s
        inside = hair - 0.030 * s * np.exp(-(temple ** 2).sum(-1) / (0.021 * s) ** 2) + 0.0045 * fbm(p, 0.022, 421) + 0.0035 * fbm(p, 0.007, 423)
        thin = ramp(inside, -0.004, 0.022)
        scalp = 0.92 * thin * (0.5 + 0.5 * ramp(2.2 * thin + 0.8 * (spots(p, 0.0012, 0.0008, 425, 0.85) - 0.5) + 0.2 * fbm(p, 0.0016, 427), 0.3, 1.3))
    parting = {'bob': 0.022, 'lob': 0.004, 'long': -0.018, 'flowing': 0.016}.get(SPEC[cid]['hair'])       # as in human_hair.STYLES
    if parting is not None:
        # the parting: a line of skin a hair's breadth or two wide, as far as the crown
        off = np.abs(p[..., 0] - middle[0] - parting * s + 0.0006 * fbm(p, 0.006, 413))
        scalp = scalp * (1 - 0.85 * np.exp(-(off / 0.0015) ** 2) * ramp(0.125 * s - (p[..., 1] - middle[1]), 0, 0.015) * ramp(p[..., 2] - middle[2], 0.03, 0.05))
    roots = 0.55 + 0.45 * spots(p, 0.0016, 0.0010, 15, 0.9)
    scalp_tone = tone(look['scalp'])
    albedo = albedo * (1 - (scalp * look['cover'] * (0.75 + 0.25 * roots))[..., None]) + scalp_tone * (scalp * look['cover'] * (0.75 + 0.25 * roots))[..., None]
    beard = np.zeros((H, W), np.float32)
    if look.get('stubble'):
        q = (p - middle) / s
        jaw = ramp(-q[..., 2], 0.048, 0.062) * ramp(0.152 - np.abs(-q[..., 2] - 0.02), 0.0, 0.02) * ramp(0.050 - q[..., 1], 0.0, 0.03)
        lip_zone = ramp(0.032 - np.abs(q[..., 0]), 0, 0.008) * ramp(-q[..., 2], 0.047, 0.051) * ramp(0.064 + q[..., 2], 0, 0.004)
        cheek = ramp(-q[..., 2] - 0.35 * np.abs(q[..., 0]), 0.034, 0.052)
        neck = ramp(0.125 + q[..., 2], 0.0, 0.03)
        beard = np.maximum(jaw * cheek * neck, lip_zone) * (1 - lip[..., 0]) * face_zone
        beard = gaussian_filter(beard, 5) * ramp(fbm(p, 0.02, 31), -1.1, -0.1)
        follicle = spots(p, 0.0013, 0.00042, 21, 0.8)
        shade = beard * look['stubble'] * (0.35 + 0.9 * follicle)
        albedo *= np.exp(-shade[..., None] * np.array([1.0, 1.0, 0.92]))

    # ---- height in millimetres
    lum = np.log(np.maximum(source.mean(-1), 1e-3))
    band = gaussian_filter(lum, 0.9) - gaussian_filter(lum, 4.5)
    coarse = gaussian_filter(lum, 3) - gaussian_filter(lum, 12)
    quiet = 1 - ramp(hair, -0.012, 0.0)
    height = np.zeros((H, W), np.float32)
    for zone in (face_zone, ~face_zone):
        use = zone & skin_only
        height[zone] += (np.clip(band / (2.5 * max(band[use].std(), 1e-6)), -1.6, 1.2) * (0.045 if zone is face_zone else 0.022))[zone] + (np.clip(coarse / (2.5 * max(coarse[use].std(), 1e-6)), -1.5, 1.5) * (0.06 if zone is face_zone else 0.035))[zone]
    height *= quiet
    # Lip lines: fine vertical furrows; skin folds over knuckles, elbows and knees; tendons and veins come from the geometry.
    q = p - middle
    furrow = np.sin(q[..., 0] / 0.00055 + 2.2 * fbm(p, 0.004, 91))
    height += lip[..., 0] * (0.045 * furrow - 0.02 * np.abs(fbm(p, 0.0016, 93)))
    along = p[..., 2] + 0.35 * p[..., 1]
    crease = np.sin(along / 0.00062 + 3.0 * fbm(p, 0.006, 95))
    height += np.clip(folds, 0, 1) * 0.05 * np.minimum(crease, 0.2) * (1 - nail_w[..., 0])
    pores = spots(p, 0.0011, 0.00042, 3, 0.75)
    pore_zone = 0.35 + 0.9 * near(p, nose_tip + np.array([0, 0.01, 0.012]), 0.034 * s)
    height -= pores * 0.030 * pore_zone * (1 - lip[..., 0]) * (1 - nail_w[..., 0]) * quiet * face_zone
    height += 0.02 * fbm(p, 0.0021, 97) * (1 - nail_w[..., 0])
    height = height * look.get('relief', 1.0)
    height = np.where(nail_w[..., 0] > 0.5, height * 0.15, height)
    height += 0.05 * gaussian_filter(nail_w[..., 0], 1.5)
    height += scalp * 0.05 * roots
    gx = np.gradient(height, axis=1) * 1e-3 / mx
    gy = np.gradient(height, axis=0) * 1e-3 / my
    n = np.stack([-gx, gy, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)

    # ---- roughness, specular occlusion, blood, nail
    q = (p - middle) / s
    oily = near(p, nose_tip + np.array([0, 0.012, 0.015]), 0.028 * s) + 0.8 * near(p, middle + np.array([0, -0.045, 0.055]) * s, 0.038 * s) + 0.35 * near(p, middle + np.array([0, -0.04, -0.105]) * s, 0.02 * s)
    rough = 0.56 - 0.13 * np.clip(oily, 0, 1) + 0.05 * fbm(p, 0.012, 61) + 0.05 * np.clip(folds, 0, 1) + 0.06 * palm[..., 0] - look.get('sheen', 0.0)
    rough += 0.05 * np.clip(-band / max(band[skin_only].std(), 1e-6), 0, 1.5)
    rough = rough * (1 - lip[..., 0]) + (0.42 + 0.06 * furrow) * lip[..., 0]
    rough = rough * (1 - nail_w[..., 0]) + 0.30 * nail_w[..., 0]
    rough = rough * (1 - edge) + 0.28 * edge
    rough = np.clip(rough + 0.12 * beard + 0.32 * scalp, 0.2, 0.95)
    pit = np.clip(1 + (height - gaussian_filter(height, 6)) / 0.09, 0.35, 1.0)
    scatter = np.clip(0.42 + 0.5 * blood + 0.25 * lip[..., 0] - 0.2 * palm[..., 0], 0, 1) * (1 - 0.8 * scalp)
    mask = np.stack([rough, pit, scatter, nail_w[..., 0]], -1)

    os.makedirs(MAPS, exist_ok=True)
    color8 = (srgb(pad(albedo, cover)) * 255 + 0.5).clip(0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(MAPS, f'{cid}-color.png'), color8[..., ::-1])
    cv2.imwrite(os.path.join(MAPS, f'{cid}-normal.png'), ((pad(n, cover) * 0.5 + 0.5) * 255 + 0.5).clip(0, 255).astype(np.uint8)[..., ::-1])
    small = cv2.resize(pad(mask, cover).astype(np.float32), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    mask8 = (small * 255 + 0.5).clip(0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(MAPS, f'{cid}-mask.png'), mask8[..., [2, 1, 0, 3]])
    print(f'{cid}: texel {np.median(mx[cover & face_zone]) * 1000:.2f} mm on the head, {np.median(mx[cover & ~face_zone]) * 1000:.2f} mm on the body')


# ---------------------------------------------------------------- shared maps

def tile_noise(size, cells, seed, power=1.0):
    """Periodic value noise."""
    rng = np.random.default_rng(seed)
    grid = rng.uniform(-1, 1, (cells, cells))
    x = np.arange(size) / size * cells
    return map_coordinates(grid, np.meshgrid(x, x, indexing='ij'), order=3, mode='grid-wrap') ** 1


def cells(size, count, seed, jitter=0.9):
    """Distances to the nearest and second nearest feature point of a periodic jittered grid, in cells, and the nearest point's random value."""
    rng = np.random.default_rng(seed)
    points = (np.stack(np.meshgrid(np.arange(count), np.arange(count), indexing='ij'), -1).reshape(-1, 2) + 0.5 + jitter * rng.uniform(-0.5, 0.5, (count * count, 2)))
    value = rng.random(count * count)
    shifts = np.array([(a, b) for a in (-count, 0, count) for b in (-count, 0, count)])
    every = (points[None] + shifts[:, None]).reshape(-1, 2)
    grid = np.stack(np.meshgrid(*(np.arange(size) / size * count,) * 2, indexing='ij'), -1).reshape(-1, 2)
    d, i = cKDTree(every).query(grid, k=2)
    return d[:, 0].reshape(size, size), d[:, 1].reshape(size, size), value[i[:, 0] % len(value)].reshape(size, size)


def micro():
    """24 mm of skin: pores joined by the fine net of lines that runs between them, as slope and height."""
    size = 512
    first, second, value = cells(size, 34, 1)
    net = ramp(second - first, 0.0, 0.34)
    small1, small2, _ = cells(size, 74, 2)
    fine = ramp(small2 - small1, 0.0, 0.4)
    pore = (1 - ramp(first, 0.05, 0.26)) * ramp(value, 0.45, 0.9)
    height = 0.020 * net + 0.008 * fine - 0.030 * pore + 0.006 * tile_noise(size, 60, 3) + 0.01 * tile_noise(size, 12, 4)
    height = gaussian_filter(height, 0.7, mode='wrap')
    step = 24.0 / size
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / (2 * step)
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / (2 * step)
    scale = 2.2
    image = np.stack([0.5 - gx * scale, 0.5 + gy * scale, (height - height.min()) / np.ptp(height)], -1)
    print('micro slope rms', np.sqrt((gx ** 2 + gy ** 2).mean()))
    cv2.imwrite(os.path.join(MAPS, 'skin-micro.png'), (image * 255 + 0.5).clip(0, 255).astype(np.uint8)[..., ::-1])


def iris():
    """Left half: the iris in polar form (u round the eye, v from the pupil's edge to the limbus): r fibre pattern, g crypts, b collarette.
    Right half: the white of the eye over azimuth and angle: r veins, g yellowing, b cloudiness."""
    size = 512
    rng = np.random.default_rng(8)
    a = np.arange(size) / size
    v, u = np.meshgrid(np.arange(size) / size, a, indexing='ij')
    fibre = np.zeros((size, size))
    for count, weight in ((70, 0.35), (130, 0.4), (260, 0.25)):
        phase, gain = rng.uniform(0, 2 * np.pi, 5), rng.uniform(0.3, 1, 5)
        wobble = sum(g * np.sin(2 * np.pi * (k + 1) * v + ph + 2 * np.pi * np.round((k + 1) * 3) * u) for k, (g, ph) in enumerate(zip(gain, phase)))
        line = np.sin(2 * np.pi * count * u + wobble * 1.1)
        strand = np.interp(u * count, np.arange(count + 1), np.r_[(r := rng.uniform(0.2, 1, count)), r[:1]])
        fibre += weight * (0.5 + 0.5 * line) * strand
    d1, _d2, val = cells(size, 11, 12)
    crypt = (1 - ramp(d1, 0.10, 0.36)) * ramp(val, 0.55, 0.8) * ramp(v, 0.22, 0.45) * ramp(1 - v, 0.12, 0.35)
    collar = np.exp(-((v - 0.30 - 0.035 * np.sin(2 * np.pi * 9 * u + 1) - 0.02 * np.sin(2 * np.pi * 17 * u)) / 0.055) ** 2)
    left = np.stack([np.clip(fibre, 0, 1), crypt, collar], -1)
    veins = np.zeros((size, size), np.float32)
    for k in range(34):
        x = rng.random() * size
        y = size * rng.uniform(0.96, 1.0)
        w = rng.uniform(0.7, 1.9)
        drift = rng.normal(0, 0.4)
        stop = size * rng.uniform(0.42, 0.72)
        while y > stop:
            nx, ny = x + drift * 3 + rng.normal(0, 2.2), y - 4
            for shift in (-size, 0, size):
                cv2.line(veins, (int((x + shift) * 8), int(y * 8)), (int((nx + shift) * 8), int(ny * 8)), float(0.25 + 0.75 * (y - stop) / size * 1.7), max(1, int(round(w))), cv2.LINE_AA, 3)
            if rng.random() < 0.05 and k < 30:
                drift = -drift + rng.normal(0, 0.5)
            x, y, w = nx, ny, max(0.5, w - 0.012)
    veins = gaussian_filter(np.clip(veins, 0, 1), 0.8, mode='wrap')
    right = np.stack([veins, ramp(v, 0.35, 1.0) * (0.6 + 0.4 * tile_noise(size, 6, 3)), 0.5 + 0.5 * tile_noise(size, 9, 5)], -1)
    image = np.concatenate([left, right], 1)
    cv2.imwrite(os.path.join(MAPS, 'eye.png'), (image * 255 + 0.5).clip(0, 255).astype(np.uint8)[..., ::-1])


def strands():
    """Eight clumps of hair side by side, roots at the top: r shade of the strand, g depth within the clump, b strand id, a cover.
    The first clumps are dense (under layers), the last are a few loose hairs (flyaways)."""
    w, h, columns, over = 1024, 1024, 8, 3
    rng = np.random.default_rng(4)
    image = np.zeros((h * over, w * over, 4), np.float32)
    col = w * over // columns
    for c in range(columns):
        count = (230, 200, 170, 140, 105, 70, 34, 11)[c]
        x0 = c * col
        order = np.sort(rng.random(count))
        for depth in order:
            spread = 0.40 if c < 6 else 0.36
            root = rng.uniform(-spread, spread)
            gather = rng.uniform(0.55, 1.0) if c < 6 else 1.0
            sway, phase = rng.uniform(0.0, 0.05), rng.uniform(0, 6.28)
            end = 1.0 if rng.random() < 0.45 else rng.uniform(0.72, 1.0)
            t = np.linspace(0, end, 60)
            x = root * (1 - (1 - gather) * t ** 1.5) + sway * np.sin(phase + t * rng.uniform(2, 5)) * t
            shade, ident = rng.uniform(0.55, 1.0), rng.random()
            width = rng.uniform(1.5, 2.6) * over / 1.6
            for k in range(len(t) - 1):
                thick = max(1, int(round(width * (1 - 0.65 * max(0, (t[k] / end - 0.6) / 0.4)))))
                p = (int((x0 + (0.5 + x[k]) * col)), int(t[k] * (h * over - 1)))
                q = (int((x0 + (0.5 + x[k + 1]) * col)), int(t[k + 1] * (h * over - 1)))
                cv2.line(image, p, q, (float(shade), float(0.25 + 0.75 * depth), float(ident), 1.0), thick)
    small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    alpha = small[..., 3:]
    rgb = small[..., :3] / np.maximum(alpha, 1e-3)
    # Spread colour under the gaps so filtering never mixes in black.
    flat = pad(rgb, alpha[..., 0] > 0.2)
    cv2.imwrite(os.path.join(MAPS, 'strands.png'), (np.concatenate([flat[..., ::-1], alpha], -1) * 255 + 0.5).clip(0, 255).astype(np.uint8))


def weave():
    """A tile of 32 threads by 32: plain weave as slope (r, g), thread height (b) and slub (a). The shader gives it its true size."""
    size, threads = 256, 16
    y, x = np.meshgrid(np.arange(size) / size * threads, np.arange(size) / size * threads, indexing='ij')
    over = (np.floor(x) + np.floor(y)) % 2
    fx, fy = x % 1 - 0.5, y % 1 - 0.5
    warp = np.sqrt(np.clip(1 - (fx / 0.48) ** 2, 0, 1)) * (0.55 + 0.45 * np.cos(np.pi * fy) * np.where(over > 0, 1, -1))
    weft = np.sqrt(np.clip(1 - (fy / 0.48) ** 2, 0, 1)) * (0.55 + 0.45 * np.cos(np.pi * fx) * np.where(over > 0, -1, 1))
    height = gaussian_filter(np.maximum(warp, weft), 0.8, mode='wrap')
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) / 2 * size / threads
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) / 2 * size / threads
    rng = np.random.default_rng(6)
    slub = np.repeat(np.repeat(rng.random((threads, threads)), size // threads, 0), size // threads, 1)
    image = np.stack([0.5 - gx * 0.11, 0.5 + gy * 0.11, height, slub], -1)
    cv2.imwrite(os.path.join(MAPS, 'weave.png'), (image[..., [2, 1, 0, 3]] * 255 + 0.5).clip(0, 255).astype(np.uint8))


def folds():
    """A tile of small folds, 0.36 m across, for cloth that has been worn: slope (r, g), height (b) and how far a fold runs before it dies (a). Ridges are narrow and the ground between
    them broad, they lean both ways off the upright and fork, and no two are alike. The shader makes them deeper where a joint bends the cloth."""
    size = 512
    rng = np.random.default_rng(43)
    fy, fx = np.meshgrid(np.fft.fftfreq(size) * size, np.fft.fftfreq(size) * size, indexing='ij')

    def field(across, upright, spread=0.45):
        """Smooth noise that repeats, `across` waves over the tile and `upright` along it."""
        r = np.hypot(fx / across, fy / upright)
        f = np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size))) * np.exp(-((r - 1) / spread) ** 2)).real
        return f / f.std()

    def bend(f, by, much):
        y, x = np.meshgrid(np.arange(size), np.arange(size), indexing='ij')
        return cv2.remap(np.pad(f, 96, mode='wrap').astype(np.float32), (x + 96 + by[0] * much).astype(np.float32), (y + 96 + by[1] * much).astype(np.float32), cv2.INTER_CUBIC)

    way = field(2, 2), field(2, 2)
    height, alive = np.zeros((size, size)), np.zeros((size, size))
    for across, upright, weight, sharp in ((4.0, 1.8, 1.0, 0.75), (7.0, 3.2, 0.42, 0.7), (12, 5.5, 0.12, 0.7)):
        ridge = np.exp(-(np.abs(bend(field(across, upright), way, 8)) / sharp) ** 1.4)          # a fold where the noise crosses nought: lines that fork and end
        lives = 1 / (1 + np.exp(-(bend(field(3, 2.5), way, 8) - 0.15) * 3.0))
        height += weight * ridge * lives
        alive = np.maximum(alive, ridge * lives * weight)
    height = gaussian_filter(height, 3.2, mode='wrap')
    height = (height - height.min()) / (np.percentile(height, 99.7) - height.min())
    metre = 0.36 / size                                                                             # a fold of full height stands 5 mm
    gx, gy = [(np.roll(height, -1, k) - np.roll(height, 1, k)) / 2 * 0.005 / metre for k in (1, 0)]
    print(f'  folds: slope {np.percentile(np.hypot(gx, gy), [50, 90, 99]).round(2)}')
    image = np.stack([0.5 - gx * 0.5, 0.5 + gy * 0.5, np.clip(height, 0, 1), np.clip(alive, 0, 1)], -1)
    cv2.imwrite(os.path.join(MAPS, 'folds.png'), (image[..., [2, 1, 0, 3]] * 255 + 0.5).clip(0, 255).astype(np.uint8))


def encode(name, color, quality=None, uastc=True):
    os.makedirs(OUT, exist_ok=True)
    command = ['toktx', '--t2', '--genmipmap', '--assign_oetf', 'srgb' if color else 'linear']
    command += ['--encode', 'uastc', '--uastc_quality', '2', '--uastc_rdo_l', '1.0', '--zcmp', '19'] if uastc else ['--encode', 'etc1s', '--clevel', '4', '--qlevel', str(quality or 200)]
    source = os.path.join(MAPS, name + '.png')      # first row at v = 0, as glTF counts
    target = os.path.join(OUT, name + '.ktx2')
    subprocess.run([*command, target, source], check=True)
    print(f'  {name}.ktx2 {os.path.getsize(target) / 1e6:.2f} MB')


if __name__ == '__main__':
    only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else None
    os.makedirs(MAPS, exist_ok=True)
    if '--shared' in sys.argv or not only:
        micro(), iris(), strands(), weave(), folds()
        for name in ('skin-micro', 'eye', 'strands', 'weave', 'folds'):
            encode(name, False)
    for cid in SPEC:
        if (not only or cid in only) and os.path.exists(os.path.join(WORK, f'{cid}-fine.npz')):
            character(cid)
            with ThreadPoolExecutor(3) as pool:            # three encoders side by side; each waits on its own process
                list(pool.map(lambda job: encode(f'{cid}-{job[0]}', job[1]), (('color', True), ('normal', False), ('mask', False))))

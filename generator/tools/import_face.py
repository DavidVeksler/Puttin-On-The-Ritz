"""The head of a charbaby build as a committed face source for our hero humans.

  python tools/import_face.py <charbaby project dir> <face id> --charbaby <checkout>
Writes assets/human-faces/<id>/: face.npz (the head's points at double density, the blink, the ears, the eyeballs, the brows of the picture), color.webp (the head's
part of the 4096 px colour map), sure.webp (a quarter of that size: how sure the bake was of each texel) and source.json. Refuses a build that
tools/check_run.py fails. Needs numpy, scipy and opencv.
"""
import argparse
import hashlib
import json
import struct
import subprocess
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator

ROOT = Path(__file__).resolve().parents[1]
COARSE = 13380                              # points of the MakeHuman body; one subdivision keeps them first and puts the face points last
FACES = 13378
STEP = 1e-5                                 # metres to a unit of the stored whole numbers
HEAD_TILE = (0.636, 1.0, 0.145, 0.825)      # u0, u1, v0, v1 of the head island, as in skin.py TILES


def edge_pairs(tri):
    """The two body points on either side of every edge point of the subdivided mesh, in the order of the edge points."""
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    e = np.unique(e[(e[:, 0] < COARSE) & (e[:, 1] >= COARSE) & (e[:, 1] < tri.max() + 1 - FACES)], axis=0)
    e = e[np.argsort(e[:, 1], kind='stable')]
    assert (np.bincount(e[:, 1] - COARSE) == 2).all(), 'an edge point without its two ends: not a MakeHuman body subdivided once'
    return e[:, 0].reshape(-1, 2)


def eyeballs(glb):
    """Centre and radius of both eyeballs, left first, from the finished model: the occlusion shell is an exact sphere round the eye."""
    data = glb.read_bytes()
    n = struct.unpack('<I', data[12:16])[0]
    doc, blob, out = json.loads(data[20:20 + n]), data[20 + n + 8:], []
    for side in ('left', 'right'):
        node = next(x for x in doc['nodes'] if x.get('name', '').endswith('eye_occlusion_' + side))
        a = doc['accessors'][doc['meshes'][node['mesh']]['primitives'][0]['attributes']['POSITION']]
        v = doc['bufferViews'][a['bufferView']]
        p = np.frombuffer(blob, '<f4', a['count'] * 3, v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, 3)[:, [0, 2, 1]] * [1, -1, 1]
        r = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)[0]
        out.append([*r[:3], np.sqrt(r[3] + r[:3] @ r[:3])])
    return np.array(out)


def brows(project, points, eyes):
    """The brows of the front picture on the fitted head: per side six rows (outwards from the eye, up, half height, darkness against the skin), metres and 0 to 1."""
    cam = next(c for c in json.loads((project / '02_face' / 'cameras.json').read_text(encoding='utf-8')).values() if c['kind'] == 'front')
    q = points @ np.array(cam['R']).T + cam['t']
    pixel = (q @ np.array(cam['K']).T)[:, :2] / q[:, 2:]
    front = (points[:, 1] < eyes[:, 1].mean() + 0.02) & (np.abs(points[:, 2] - eyes[0, 2] - 0.01) < 0.04)
    place = LinearNDInterpolator(pixel[front], points[front][:, [0, 2]])
    grey = cv2.GaussianBlur(cv2.imread(cam['image_path'], 0).astype(np.float32), (0, 0), 1.5)
    mask = cv2.resize(cv2.imread(str(Path(cam['masks_dir']) / 'brows.png'), 0), grey.shape[::-1]) > 127
    out = []
    for eye, sx in zip(eyes, (1, -1)):
        middle = np.array(cam['K']) @ (np.array(cam['R']) @ eye[:3] + cam['t'])
        ys, xs = np.nonzero(mask & (np.sign(np.arange(grey.shape[1]) - cam['K'][0][2]) == np.sign(middle[0] / middle[2] - cam['K'][0][2])))
        xz = place(np.c_[xs, ys])
        ok = np.isfinite(xz[:, 0])
        outwards, up = (xz[ok, 0] - eye[0]) * sx, xz[ok, 1] - eye[2]
        # darkness against the skin at the mask's own rim, so a shadow over the eye does not count as brow
        skin = np.percentile(grey[ys[ok], xs[ok]], 90)
        dark = np.clip(1 - grey[ys[ok], xs[ok]] / skin - 0.06, 0, None)
        edges, rows = np.linspace(*np.percentile(np.repeat(outwards, (dark * 40).astype(int)), [1.5, 98.5]), 7), []
        for a, b in zip(edges, edges[1:]):
            k = (outwards >= a) & (outwards < b)
            z = np.average(up[k], weights=dark[k])
            rows.append([(a + b) / 2, z, 1.35 * np.sqrt(np.average((up[k] - z) ** 2, weights=dark[k])), dark[k].mean()])
        rows = np.array(rows)
        # the arc runs from end to end, not from the middle of the first piece to the middle of the last
        for i, j, x in ((0, 1, edges[0]), (-1, -2, edges[-1])):
            slope = (rows[i, 1] - rows[j, 1]) / (rows[i, 0] - rows[j, 0])
            rows[i, 1] += slope * (x - rows[i, 0])
            rows[i, 0] = x
        out.append(rows)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('project', type=Path)
    ap.add_argument('id')
    ap.add_argument('--charbaby', type=Path, required=True)
    ap.add_argument('--note', type=Path, help='a JSON object merged into source.json: how the pictures were made')
    a = ap.parse_args()
    check = subprocess.run([sys.executable, str(ROOT / 'tools/check_run.py'), str(a.project), '--charbaby', str(a.charbaby)], capture_output=True, text=True)
    print(check.stdout + check.stderr, end='')
    if check.returncode:
        sys.exit(1)
    fit = np.load(a.project / '02_face' / 'face_fitted.npz', allow_pickle=True)
    points, names = fit['verts'].astype(float), [str(n) for n in fit['morph_names']]
    pairs = edge_pairs(fit['faces'])
    eyes = eyeballs(a.project / '03_skin' / 'skin_baked.glb')
    origin = eyes[:, :3].mean(0)
    whole = np.round((points - origin) / STEP)
    head = np.abs(whole).max(1) < 32767      # all of the head and neck; the hands and feet, which nobody reads, are out of range
    stored = np.where(head[:, None], whole, -32768).astype(np.int16)
    blink = np.stack([fit['morph_deltas'][names.index(n)] for n in ('eyeBlinkLeft', 'eyeBlinkRight')])
    out = ROOT / 'assets' / 'human-faces' / a.id
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'face.npz', points=stored, blink=np.round(blink / 1e-6).astype(np.int16), pairs=pairs.astype(np.int16), origin=origin, step=STEP, ears=np.packbits(fit['region_labels'] == 8), eyes=eyes, brows=brows(a.project, points[:], eyes))
    color = cv2.imread(str(a.project / '03_skin' / 'skin_albedo.png'))
    sure = cv2.imread(str(a.project / '03_skin' / 'skin_confidence.png'), 0)
    h, w = color.shape[:2]
    u0, u1, v0, v1 = HEAD_TILE
    box = (round((1 - v1) * h), round((1 - v0) * h), round(u0 * w), w)
    crop, seen = (i[box[0]:box[1], box[2]:box[3]] for i in (color, cv2.resize(sure, (w, h))))
    cv2.imwrite(str(out / 'color.webp'), crop, [cv2.IMWRITE_WEBP_QUALITY, 100])
    cv2.imwrite(str(out / 'sure.webp'), cv2.resize(seen, (crop.shape[1] // 4, crop.shape[0] // 4), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_WEBP_QUALITY, 90])
    revision = subprocess.run(['git', '-C', str(a.charbaby), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    recipe = json.loads((a.project / 'recipe.json').read_text(encoding='utf-8'))
    source = {'id': a.id, 'imported': date.today().isoformat(), 'charbaby': revision, 'check_run': check.stdout.strip(), 'phenotype': recipe['base']['phenotype'],
              'pictures_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(recipe['refs_dir']).glob('*.png'))}, 'color_box': box, 'color_map': [w, h]}
    if a.note:
        source.update(json.loads(a.note.read_text(encoding='utf-8')))
    (out / 'source.json').write_text(json.dumps(source, indent=1) + '\n', encoding='utf-8', newline='\n')
    print({f.name: f'{f.stat().st_size / 1e6:.2f} MB' for f in out.iterdir()}, 'brows', np.round(np.load(out / 'face.npz')['brows'] * [1e3, 1e3, 1e3, 1], 2).tolist())


if __name__ == '__main__':
    main()

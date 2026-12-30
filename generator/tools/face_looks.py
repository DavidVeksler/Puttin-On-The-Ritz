"""The expressions of a picture face: `smile` and `brow` in assets/human-faces/<id>/face.npz, composed from the shapes charbaby fitted to that very face.

  python tools/face_looks.py <id> [<id> ...]
Whole numbers of a micrometre, like the blink. assets/human-faces/looks.npz is the mean of eleven faces, for people whose head has no fit of its own.
"""
import sys

import numpy as np

from settings import HEADS, ROOT

# A closed, easy smile at 1: the corners go out and up, the cheeks rise. Brow at 1: both raised, the inner ends a little more.
LOOKS = {'smile': {'mouthSmile': 0.42, 'cheekSquint': 0.42, 'mouthDimple': 0.18, 'mouthStretch': 0.06}, 'brow': {'browInnerUp': 0.85, 'browOuterUp': 0.75}}


def compose(names, deltas):
    out = {}
    for look, mix in LOOKS.items():
        out[look] = sum(share * deltas[i] for part, share in mix.items() for i, n in enumerate(names) if n in (part, part + 'Left', part + 'Right'))
    return out


def main():
    for i in sys.argv[1:]:
        file = ROOT / 'assets/human-faces' / i / 'face.npz'
        f, fit = {**np.load(file)}, np.load(HEADS / i / '02_face/face_fitted.npz', allow_pickle=True)
        raw = f['points']
        known = (raw != -32768).all(1)
        if len(raw) != len(fit['verts']) or np.abs(raw[known] * float(f['step']) + f['origin'] - fit['verts'][known]).max() > 2e-5:
            sys.exit(f'{i}: the fit on disk is not the one this face came from')
        for k, v in compose([str(n) for n in fit['morph_names']], fit['morph_deltas'].astype(float)).items():
            f[k] = np.round(v / 1e-6).astype(np.int16)
            print(f'{i}: {k} moves up to {np.linalg.norm(v, axis=1).max() * 1000:.1f} mm')
        np.savez_compressed(file, **f)


if __name__ == '__main__':
    main()

"""How far each eye of the front picture stands open: the area between its lids over its width squared, from the outline of the lids (16 points per eye).   python tools/lids.py <person>..."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
for w in sys.argv[1:]:
    (ROOT/f'out/{w}').mkdir(parents=True, exist_ok=True); (ROOT/f'out/{w}/eyes.json').write_text(json.dumps({'eyes': np.load(ROOT/f'inputs/people/{w}/face.npz')['eyes'].tolist()}))          # where the eyes are in the fitted head
    p = np.load(ROOT/f'inputs/people/{w}/front-eyelid_landmarks.npy').reshape(-1, 16, 2).astype(float); out = []
    for e in p: x, y = e.T; out.append(float(abs(np.dot(x, np.roll(y, 1))-np.dot(y, np.roll(x, 1)))/2/np.sum((e[8]-e[0])**2)))
    out = out if p[0, :, 0].mean() > p[1, :, 0].mean() else out[::-1]          # the person's left eye is on the right of the picture
    (ROOT/f'out/{w}/lids.json').write_text(json.dumps({'open': [round(x, 4) for x in out]})); print(w, out)

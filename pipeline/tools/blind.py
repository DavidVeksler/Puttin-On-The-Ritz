"""The blind comparison.   python tools/blind.py list   -> out/blind.json for tools/shoot.mjs;   sheets -> out/blind/*.jpg and the key (kept apart).
Two questions: `hair` (the new face on both, today's hair against the new cut) and `whole` (today's person against the new one). Left and right are drawn by lot."""
import json, random, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; PEOPLE = sys.argv[2:]
if not PEOPLE: raise SystemExit('Pass the fitted character ids as arguments after list or sheets')
SHOTS = {'studio': dict(yaw=-32, light='studio', fov=15), 'sun': dict(yaw=22, light='beach', fov=15), 'evening': dict(yaw=5, light='evening', fov=15), 'far': dict(yaw=-15, light='beach', fov=22, distance=2.6, drop=.12)}
LOOKS = {'today': 'today', 'skin': 'face+eyes', 'whole': 'new'}
if sys.argv[1] == 'list': (ROOT/'out/blind.json').write_text(json.dumps([dict(file=f'blind/{w}-{s}-{l}.png', id=w, look=v, **q) for w in PEOPLE for l, v in LOOKS.items() for s, q in SHOTS.items()]))
else:
    lot, key = random.Random(20261230), {}; font = cv2.FONT_HERSHEY_SIMPLEX
    for kind, was in (('hair', 'skin'), ('whole', 'today')):
        for w in PEOPLE:
            for s in SHOTS:
                n = f'{len(key)+1:02d}'; left = lot.random() < .5; a, b = (cv2.imread(str(ROOT/f'out/blind/{w}-{s}-{l}.png')) for l in (('whole', was) if left else (was, 'whole')))
                cv2.imwrite(str(ROOT/f'out/blind/pair-{n}.jpg'), np.hstack([a, np.full((a.shape[0], 12, 3), 255, np.uint8), b]), [1, 93]); key[n] = {'kind': kind, 'person': w, 'shot': s, 'new': 'A' if left else 'B'}
    (ROOT/'out/blind-key.json').write_text(json.dumps(key, indent=1)); print(len(key), 'pairs')

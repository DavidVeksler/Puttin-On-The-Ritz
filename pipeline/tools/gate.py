"""The gate: a person drawn through the picture's own camera under its solved light, against the picture.
  python tools/gate.py list <person>...      writes out/gate.json for tools/shoot.mjs
  python tools/gate.py score <person>...     scores the pictures: today against new
colour   mean Lab distance over skin zones after the overall brightness is matched (the light solve leaves it open); lower is better
variety  spread of a* and b* over the skin against the picture's; 1 is right
detail   fine contrast (0.7 to 3 mm) on the cheeks and forehead against the picture's; 1 is right
eyes     mean Lab distance over the open eyes and their rims; lower is better"""
import json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; mode, who = sys.argv[1], sys.argv[2:]; LOOKS = ('today', 'new'); N = 1024
if mode == 'list':
    (ROOT/'out/gate.json').write_text(json.dumps([dict(file=f'gate/{w}-{l}.png', id=w, look=l, view='front', light='picture', flat=True, exposure=.5, hide=['hair']) for w in who for l in LOOKS])); sys.exit()
lab = lambda x: cv2.cvtColor(x.astype(np.float32)/255, cv2.COLOR_BGR2Lab)
def norm(img, m):                       # equal median brightness on the skin, in linear light
    x = np.clip(img/255., 0, 1); l = np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4); l = l*(.30/np.median(l[m] @ [.0722, .7152, .2126])); l = np.clip(l, 0, 1)
    return (np.where(l <= .0031308, l*12.92, 1.055*l**(1/2.4)-.055)*255).astype(np.float32)
out = {}
for w in who:
    src = ROOT/'inputs/people'/w; pic = cv2.resize(cv2.imread(str(src/'front.png')), (N, N), interpolation=cv2.INTER_AREA)
    M = {k: cv2.resize(cv2.imread(str(src/f'masks/front-{k}.png'), 0), (N, N)) > 127 for k in ('face', 'eyes', 'brows', 'lips', 'hair', 'scalp_hair')}
    grow = lambda m, r: cv2.dilate(m.astype(np.uint8), np.ones((r, r))) > 0
    skin = (cv2.erode(M['face'].astype(np.uint8), np.ones((25, 25))) > 0) & ~grow(M['eyes'] | M['brows'] | M['hair'] | M['scalp_hair'], 17) & ~grow(M['lips'], 9); eyes = grow(M['eyes'], 9)
    ys, xs = np.nonzero(skin); x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max(); P = lab(norm(pic, skin)); row = {}
    for l in LOOKS:
        A = lab(norm(cv2.imread(str(ROOT/f'out/gate/{w}-{l}.png')), skin)); z = []
        for i in range(5):
            for j in range(4):
                c = np.zeros_like(skin); c[y0+(y1-y0)*i//5:y0+(y1-y0)*(i+1)//5, x0+(x1-x0)*j//4:x0+(x1-x0)*(j+1)//4] = True; c &= skin
                if c.sum() > 400: z.append(np.linalg.norm(P[c].mean(0)-A[c].mean(0)))
        z.append(np.linalg.norm(P[M['lips']].mean(0)-A[M['lips']].mean(0)))
        s = lambda X: np.mean([cv2.GaussianBlur(X[..., k], (0, 0), 4)[skin].std() for k in (1, 2)]); f = lambda X: (cv2.GaussianBlur(X[..., 0], (0, 0), .8)-cv2.GaussianBlur(X[..., 0], (0, 0), 4))[skin].std()
        b = lambda X: cv2.GaussianBlur(X, (0, 0), 2)
        row[l] = {'colour': round(float(np.mean(z)), 2), 'variety': round(float(s(A)/s(P)), 2), 'detail': round(float(f(A)/f(P)), 2), 'eyes': round(float(np.linalg.norm(b(P)-b(A), axis=-1)[eyes].mean()), 2)}
    out[w] = row; print(w, *(f'{l}: {row[l]}' for l in LOOKS), sep='\n   ')
(ROOT/'out/gate-scores.json').write_text(json.dumps(out, indent=1))

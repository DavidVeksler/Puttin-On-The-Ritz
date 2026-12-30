"""A person without pictures (made before them, or a child, whose builder files are deleted): skull, lids and face map from the model and skin they have today. They stay who they are; eyes, hair and shared parts are new.
  python tools/from_model.py <person>...     needs `npm run dev`; writes what lids.py, hair.py skull and face_map.py write for the others"""
import json, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
import face_map as fm, hair
ROOT = Path(__file__).resolve().parents[1]; PEOPLE = json.loads((ROOT/'people/people.json').read_text())
KTX = str(Path(os.environ.get('KTX_BIN', '')) / 'ktx')
OPEN = .232          # how far eyes stand open in the pictures of the others: 0.223 to 0.241
def main(who):
    out = ROOT/'out'/who; h = json.loads((out/'head.json').read_text()); save = lambda f, x: (out/f).write_text(json.dumps(x)); p = np.array(h['points']).reshape(-1, 3)
    save('eyes.json', {'eyes': h['eyes']}); save('lids.json', {'open': [OPEN, OPEN]})
    ear = (np.abs(p[:, 0]) > .066) & (p[:, 1] > .055) & (p[:, 1] < .125) & (p[:, 2] < .035) & (p[:, 2] > -.06)
    R = hair.skull_of(p-hair.MIDDLE, np.where(ear, 8, 0)); save('skull.json', {'az': hair.AZ, 'el': hair.EL, 'mm10': (R*1e4).round().astype(int).reshape(-1).tolist()})
    body = out/'body.png'
    if not body.exists(): subprocess.run([KTX, 'extract', '--transcode', 'rgba8', '--level', '0', str(ROOT/f'baseline/public/textures/humans/{who}-color.ktx2'), str(body)], check=True)
    shared = PEOPLE[who].get('body', 'own'); own = shared == 'own'; n = fm.SIZE; u0, u1, v0, v1 = fm.BOX['box']; gx, gy = np.meshgrid(u0+(np.arange(n)+.5)/n*(u1-u0), v1-(np.arange(n)+.5)/n*(v1-v0))
    def tile(w): a = fm.lin(cv2.imread(str(ROOT/f'out/{w}/body.png'))[..., 2::-1]/255.); hh, ww = a.shape[:2]; return cv2.remap(a, ((2+(gx-.636)/.364)/3*ww-.5).astype(np.float32), ((.825-gy)/.68*hh-.5).astype(np.float32), cv2.INTER_CUBIC).clip(1e-3, 1)
    c = tile(who); mm = .19; e = np.minimum.reduce([np.arange(n)[None].repeat(n, 0), np.arange(n)[:, None].repeat(n, 1), n-1-np.arange(n)[None].repeat(n, 0), n-1-np.arange(n)[:, None].repeat(n, 1)])*mm; a = np.clip((e-2)/14, 0, 1); a = a*a*(3-2*a)
    y = np.log(np.maximum(c@fm.LUM, 1e-3)); hgt = np.clip(fm.blur(y, .35/mm)-fm.blur(y, 1.6/mm), -.18, .12); gyy, gxx = np.gradient(fm.blur(hgt, .5)); k = 1.3
    # the shine of a face is greatest on forehead, nose and chin: the average of the others' maps
    rough = cv2.imread(str(ROOT/'baseline/roughness.png'), cv2.IMREAD_GRAYSCALE)/255.
    write = lambda f, x: cv2.imwrite(str(out/f'{f}.png'), (np.clip(x, 0, 1)*255).round().astype(np.uint8)); write('face-color-shared', np.dstack([fm.srgb(c)[..., ::-1], a])); write('face-detail-shared', np.dstack([rough, .5-gyy*k*.5, .5-gxx*k*.5]))
    mid = slice(n//3, 2*n//3)
    save('tint.json', {'body': who, 'tint': [1, 1, 1]} if own else {'body': shared, 'tint': (np.median(c[mid, mid].reshape(-1, 3), 0)/np.median(tile(shared)[mid, mid].reshape(-1, 3), 0)).round(4).tolist()})
    look = json.loads((ROOT/'baseline/assets/human-characters.json').read_text(encoding='utf8'))['characters'][who]['look']; brow = look['brow'].lstrip('#'); save('look.json', {'brow': fm.lin(np.array([int(brow[i:i+2], 16)/255 for i in (0, 2, 4)])).round(4).tolist()})
    print(who, 'today open', round(h['open'], 3), 'tint', (out/'tint.json').read_text())
if __name__ == '__main__':
    subprocess.run(['node', 'tools/heads.mjs', *sys.argv[1:]], cwd=ROOT, check=True); [main(w) for w in sys.argv[1:]]; subprocess.run([sys.executable, 'tools/pack.py', *sys.argv[1:]], cwd=ROOT, check=True)

"""Before and after, five sides a person, one sheet.   python tools/look.py <sheet.jpg> <light> <person[:cut]>...   Needs `npm run dev`."""
import json, os, subprocess, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT/'out/look'; OUT.mkdir(parents=True, exist_ok=True); SIDES = ((0, 0), (-38, 4), (-90, 4), (180, 6), (30, 38))
sheet, light, *who = sys.argv[1:]; jobs = []; rows = []; old = '--no-old' in who; who = [w for w in who if w != '--no-old']
for w in who:
    p, _, cut = w.partition(':')
    for tag, look in (('old', 'today'), ('new', f"face+eyes+hair{'='+cut if cut else ''}+lean")):
        if tag == 'old' and old: continue
        row = []
        for k, (yaw, pitch) in enumerate(SIDES): f = f'look/{p}-{cut}-{tag}{k}-{light}.png'; jobs.append(dict(file=f, id=p, look=look, light=light, yaw=yaw, pitch=pitch, distance=1.5, drop=.07, fov=19)); row.append(f)
        rows.append((f'{p} {cut} {tag}', row))
(OUT/f'{light}.json').write_text(json.dumps(jobs)); r = subprocess.run(['node', 'tools/shoot.mjs', f'out/look/{light}.json', '512'], cwd=ROOT, check=True, capture_output=True, text=True); print(*[l[:400] for l in (r.stdout+r.stderr).splitlines() if '[browser' not in l][:12], sep='\n')
out = []
for name, row in rows: i = np.hstack([cv2.imread(str(ROOT/'out'/f)) for f in row]); cv2.putText(i, name, (8, 24), 0, .75, (0, 0, 200), 2); out.append(i)
cv2.imwrite(sheet, np.vstack(out), [1, 86])

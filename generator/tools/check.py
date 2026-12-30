"""Quick check of the generator's files, without Blender, a GPU or the network: python tools/check.py"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

import adults

ROOT = Path(__file__).resolve().parents[1]
bad = []
code = [*sorted((ROOT / 'blender').glob('*.py')), *sorted((ROOT / 'tools').glob('*.py'))]
for f in code:
    ast.parse(f.read_text(encoding='utf-8'), str(f))
for f in sorted((ROOT / 'tools').glob('*.mjs')):
    if subprocess.run(['node', '--check', str(f)]).returncode:
        bad.append(f'{f.name} does not parse')
read = lambda name: json.loads((ROOT / 'assets' / name).read_text(encoding='utf-8'))
people, outfits = read('human-characters.json')['characters'], read('human-wardrobe/wardrobe.json')['outfits']
skins = {k.split('/')[1] for k in read('makehuman-sources.json')['packs']['makehuman_system_assets']['used']}
sewn = {'boardshorts', 'sarong', 'bikini', 'duty', 'lifeguard-suit'}
for name, p in people.items():
    try:
        adults.check(name, p)
    except SystemExit as e:
        bad.append(str(e))
    if 'actor' in p and p['actor'] not in people:
        bad.append(f'{name}: no actor {p["actor"]}')
    if p.get('face') and not (ROOT / 'assets/human-faces' / p['face'] / 'face.npz').exists():
        bad.append(f'{name}: no face {p["face"]}')
    if p.get('wear') and p['wear'] not in sewn and not (ROOT / f'assets/human-wardrobe/{p["wear"]}.npz').exists():
        bad.append(f'{name}: no garment {p["wear"]}')
    if 'skin' in p and p['skin']['source'] not in skins:
        bad.append(f'{name}: {p["skin"]["source"]} is not listed in makehuman-sources.json')
for f in sorted((ROOT / 'assets/human-wardrobe').glob('*.npz')):
    np.load(f)['body']                               # raises on a pickle: these files hold numbers only
    if f.stem not in outfits:
        bad.append(f'{f.name} is not in wardrobe.json')
for f in [*code, *(ROOT / 'tools').glob('*.mjs'), *(ROOT / 'assets').rglob('*.json'), ROOT / 'build.ps1']:
    hit = re.search(r'[A-Z]:[\\/]+Users[\\/]|/home/\w|/Users/\w', f.read_text(encoding='utf-8'))
    if hit and f.name != 'check.py':
        bad.append(f'{f.name}: a path of one computer: {hit[0]}')
print('\n'.join(bad) or f'ok: {len(people)} people, {len(outfits)} outfits, {len(code)} Python files')
sys.exit(bool(bad))

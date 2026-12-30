"""A person's entry in assets/human-characters.json, read from the pictures instead of typed in.

  python tools/person_entry.py <id> --pictures <refs/id> --sex male|female --age 35 --ancestry asian [--height 1.75] [--hair short] [--wear tee] [--measure]
Runs in the charbaby environment (mediapipe, opencv). Colours of the eyes, brows, lips and hair come from the front picture, the skin's from the head's colour map after charbaby took the
light out; nails and the rims of eyes and nose follow the skin tone the way they do over the people already in the file. Haircut, outfit, its
colours, height and build are drawn by the id unless given. An entry made by hand is never overwritten.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adults  # noqa: E402
import settings  # noqa: E402
import wardrobe_choice  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / 'assets' / 'human-characters.json'
# The light was taken out of the pictures a little too well: the first woman's map is this much darker than the tone that looks like her picture.
BRIGHTEN = 1.35
PALEST = 73                  # Lab lightness: Krea lights fair faces brighter than skin is, and in the sun that reads as chalk
HEIGHT = {'male': 1.76, 'female': 1.64}
# What a person gets who was not told: drawn by the id, so that the same person always comes out the same. Haircuts are names in human_hair.STYLES and human_face.SHELLS.
# fringe and pixie are left out: a slit shows at the crown, where the hair combed forward meets the hair that falls
CUTS = {'male': ('short', 'crew', 'swept', 'parted'), 'female': ('bob', 'lob', 'long', 'bun', 'topknot', 'ponytail')}
CURLS = {'male': ('cropped', 'cropped', 'coils'), 'female': ('cropped', 'coils', 'bun', 'topknot')}                    # for tightly curled hair
OUTFITS = json.loads((ROOT / 'assets/human-wardrobe/wardrobe.json').read_text(encoding='utf-8'))['outfits']
WEARS = {sex: sorted(n for n, o in OUTFITS.items() if o['for'] in (sex, 'both') and (ROOT / f'assets/human-wardrobe/{n}.npz').exists()) for sex in ('male', 'female')}
# top, bottom, shoes, trim, seams; colours of the city's clothes, none of them a uniform's
PALETTES = (('#d9d4c7', '#3b4552', '#2a2a2c', '#8a8f94', '#a9a69b'), ('#4f6b6a', '#c3b79f', '#4a3a2e', '#8f8a7d', '#46605f'), ('#8a4b3c', '#3a3f46', '#2c2723', '#a08a6c', '#7a4236'), ('#2f3f58', '#a89f8c', '#3b2f27', '#8a8f94', '#435269'),
            ('#c9a35b', '#46505a', '#2b2b2d', '#6f6a60', '#b08f50'), ('#6d7f63', '#4b443b', '#352c25', '#9a9484', '#5f7056'), ('#7d5566', '#33363f', '#29272b', '#8c8790', '#6e4a5a'), ('#aebfc6', '#2f3d4a', '#d6d2c8', '#7f8b92', '#94a5ad'))
SCULPT = {'male': 0.82, 'female': 0.9}
SKIN = {'cover': 0.92, 'flush': 0.8, 'knuckle': 0.08, 'sun': 0.08, 'freckles': 0.05, 'contrast': 1.0, 'broad': 0.5, 'relief': 0.5}
CHILD_HEIGHT = ((6, 1.16), (8, 1.28), (10, 1.38), (12, 1.50), (14, 1.62), (16, 1.69), (18, 1.72))
SKIN = {'male': {'cover': 0.82, 'stubble': 0.2, 'flush': 0.9, 'knuckle': 0.2, 'sun': 0.1, 'freckles': 0.05, 'contrast': 1.1, 'broad': 0.5, 'sheen': 0.04},
        'female': {'cover': 0.95, 'flush': 0.95, 'knuckle': 0.12, 'knee': 0.15, 'sun': 0.1, 'freckles': 0.1, 'contrast': 1.1, 'broad': 0.55}}


def to_lab(hexed):
    h = hexed.lstrip('#')
    return cv2.cvtColor(np.float32([[[int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)


def to_hex(lab):
    rgb = cv2.cvtColor(np.float32([[np.asarray(lab, float)]]), cv2.COLOR_LAB2RGB)[0, 0]
    return ''.join(f'{int(round(float(np.clip(v, 0, 1)) * 255)):02x}' for v in rgb)


def lightened(lab, factor):
    """The colour with `factor` times the light."""
    y = ((lab[0] + 16) / 116) ** 3 * factor
    return np.array([116 * min(y, 1) ** (1 / 3) - 16, lab[1], lab[2]])


def picture_colours(front):
    """Iris, brow and hair of the front picture as Lab, and the way from skin to lips."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    model = settings.landmarker()
    finder = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model))))
    image = cv2.imread(str(front))[..., ::-1].copy()
    h, w = image.shape[:2]
    points = np.array([[q.x * w, q.y * h] for q in finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=image)).face_landmarks[0]])
    lab = cv2.cvtColor(np.float32(image) / 255, cv2.COLOR_RGB2LAB)
    y, x = np.mgrid[:h, :w]
    iris = []
    for c, ring in ((468, (469, 470, 471, 472)), (473, (474, 475, 476, 477))):
        r = np.linalg.norm(points[list(ring)] - points[c], axis=1).mean()
        away = np.hypot(x - points[c][0], y - points[c][1]) / r
        # between pupil and rim, the lower half: the upper lies in the lid's shadow; without the window's reflection
        iris.append(lab[(away > 0.50) & (away < 0.82) & (y > points[c][1])])
    iris = np.concatenate(iris)
    iris = iris[iris[:, 0] < np.percentile(iris[:, 0], 85)]
    brow = []
    for arc in ((70, 63, 105, 66, 107, 55, 65, 52, 53, 46), (300, 293, 334, 296, 336, 285, 295, 282, 283, 276)):
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [points[list(arc)].astype(np.int32)], 1)
        brow.append(lab[mask > 0])
    brow = np.concatenate(brow)
    # skin shows between brow hairs in a picture: the hairs themselves are darker than its darkest part
    brow = brow[brow[:, 0] < np.percentile(brow[:, 0], 12)] * [0.75, 0.8, 0.8]
    # the hair above the forehead: the darker part of a band from the hairline to the crown, clear of the background
    face = np.linalg.norm(points[10] - points[152])
    ground = np.median(lab[: h // 60], axis=(0, 1))
    band = (np.abs(x - points[10][0]) < 0.30 * face) & (y < points[10][1] - 0.06 * face) & (np.linalg.norm(lab - ground, axis=2) > 18)
    skin = np.median(lab[(np.hypot(x - points[151][0], y - points[151][1]) < 0.06 * face)], axis=0)
    hair = lab[band & (lab[..., 0] < skin[0] - 12)]
    # the lips against the skin beside them: how much darker and redder this person's are
    outer, inner = [np.zeros((h, w), np.uint8) for _ in range(2)]
    cv2.fillPoly(outer, [points[[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]].astype(np.int32)], 1)
    cv2.fillPoly(inner, [points[[78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]].astype(np.int32)], 1)
    red = cv2.erode(outer - cv2.dilate(inner, np.ones((5, 5), np.uint8)) * outer, np.ones((5, 5), np.uint8)) > 0
    cheeks = np.concatenate([lab[np.hypot(x - points[i][0], y - points[i][1]) < 0.05 * face] for i in (205, 425)])
    return np.median(iris, 0), np.median(brow, 0), np.median(hair, 0) if len(hair) > 2000 else None, np.median(lab[red], 0) - np.median(cheeks, 0)


def skin_tone(face):
    folder = ROOT / 'assets' / 'human-faces' / face
    lab = cv2.cvtColor(np.float32(cv2.imread(str(folder / 'color.webp'))[..., ::-1]) / 255, cv2.COLOR_RGB2LAB)
    sure = cv2.resize(cv2.imread(str(folder / 'sure.webp'), 0), lab.shape[1::-1])
    return np.minimum(lightened(np.median(lab[sure > 230], axis=0), BRIGHTEN), [PALEST, 99, 99])


def follow(people, tone, key):
    """`key` (lips, nails, rim) for a skin tone: its distance from the tone, as a straight line over the people whose colours were set by eye."""
    known = [(to_lab(p['skin']['tone']), to_lab(p['skin'][key])) for p in people if 'skin' in p and 'derived' not in p]
    a = np.array([[t[0], 1] for t, _ in known])
    line = np.linalg.lstsq(a, np.array([c - t for t, c in known]), rcond=None)[0]
    return tone + np.array([np.clip(tone[0], a[:, 0].min(), a[:, 0].max()), 1]) @ line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('id')
    ap.add_argument('--pictures', type=Path, required=True)
    ap.add_argument('--face')
    ap.add_argument('--sex', choices=('male', 'female'), required=True)
    ap.add_argument('--age', type=float, required=True)
    ap.add_argument('--ancestry', choices=('african', 'asian', 'caucasian'), required=True)
    ap.add_argument('--height', type=float)
    ap.add_argument('--hair')
    ap.add_argument('--wear')
    ap.add_argument('--home', choices=(*wardrobe_choice.HOMES, 'unknown'), default='unknown', help='one of five named accent colours, worn on the top piece')
    ap.add_argument('--taste', default='', help='two cues with a comma, as the looks in wardrobe.json name them')
    ap.add_argument('--activity', default='everyday')
    ap.add_argument('--avoid', default='', help='haircuts and outfits not to draw, with commas')
    ap.add_argument('--build', type=float, nargs=2, metavar=('MUSCLE', 'WEIGHT'), help='0 to 1 each; 0.5 is average')
    ap.add_argument('--about', default='')
    ap.add_argument('--measure', action='store_true', help='print the colours and write nothing')
    a = ap.parse_args()
    document = json.loads(FILE.read_text(encoding='utf-8'))
    people, face = document['characters'], a.face or a.id
    iris, brow, hair, lips = picture_colours(a.pictures / 'front.png')
    tone = skin_tone(face)
    hair = brow if hair is None else hair
    hair = np.minimum(hair, [60, 60, 60])
    print('iris', to_hex(iris), iris.round(1), 'brow', to_hex(brow), brow.round(1), 'hair', to_hex(hair), hair.round(1), 'tone', to_hex(tone), tone.round(1), 'lips', to_hex(tone + lips), lips.round(1))
    if a.measure:
        return
    draw = random.Random(a.id)
    if a.age < adults.ADULT:
        raise SystemExit('this generator makes adults only')
    others = [c for k, c in json.loads(FILE.read_text(encoding='utf-8'))['characters'].items() if 'face' in c and k != a.id]

    def rare(choices, used):
        """What the people so far have least of, so that a night's people do not come out in one shirt."""
        choices = [c for c in dict.fromkeys(choices) if c not in a.avoid.split(',')] or list(choices)
        least = min(used.count(c) for c in choices)
        return draw.choice([c for c in choices if used.count(c) == least])
    light = hair[0] > 45
    hair = np.minimum(hair, [50, 60, 60])                   # in the sun grey hair came out white
    # and the short cards of a crew cut show one by one in it
    cut = a.hair or rare([c for c in (CURLS if a.ancestry == 'african' else CUTS)[a.sex] if not (light and c == 'crew')], [c.get('hair') for c in others])
    # the clothes go by the person's record, never by the name: the number that settles a tie is drawn once and kept
    before = people.get(a.id, {})
    record = {'base': a.sex, 'activity': a.activity, 'home': a.home if a.home != 'unknown' else before.get('home', 'unknown'),
              'taste': [t.strip() for t in a.taste.split(',') if t.strip()] or before.get('taste', []), 'draw': before.get('draw', random.SystemRandom().randrange(1000))}
    made = {n: o for n, o in OUTFITS.items() if (ROOT / f'assets/human-wardrobe/{n}.npz').exists() and n not in a.avoid.split(',')}
    wear = a.wear or (wardrobe_choice.choose(made, record) or rare(WEARS[a.sex], [c.get('wear') for c in others]))
    if wear not in OUTFITS and wear not in ('boardshorts', 'sarong', 'bikini', 'duty'):     # a removed outfit (the climate rule) is not worn by name either
        raise SystemExit(f'{wear}: no such outfit in wardrobe.json')
    colour = dict(zip([p[0] for p in PALETTES], PALETTES))[rare([p[0] for p in PALETTES], [c.get('look', {}).get('cloth', {}).get('colors', [''])[0] for c in others])]
    muscle, weight = a.build or (round(min(0.72, max(0.35, draw.gauss(0.5, 0.08))), 2), round(min(0.72, max(0.36, draw.gauss(0.52, 0.08))), 2))
    height = a.height or round(HEIGHT[a.sex] + min(0.12, max(-0.12, draw.gauss(0, 0.055))), 2)
    photo = f"{'young' if a.age < 40 else 'middleage' if a.age < 60 else 'old'}_{a.ancestry}_{a.sex}"
    old_suits = [p['look']['cloth'] for p in people.values() if p.get('wear') == wear]
    cloth = old_suits[0] if wear in ('boardshorts', 'sarong', 'bikini', 'duty') else {
        'colors': [colour[0], colour[1], *colour[2:4]], 'thread': colour[4], 'threads': 4200, 'relief': 0.12, 'roughness': 0.84, 'fuzz': 0.1, 'sheer': 0.0}
    if wear in OUTFITS:
        cloth = wardrobe_choice.cloth(OUTFITS[wear], record)
    lab = lambda l, c=1.0: '#' + to_hex([l, hair[1] * c, hair[2] * c])
    colours = {'color': lab(hair[0] + 4)} if cut in ('cropped', 'coils') else {'root': lab(hair[0]), 'tip': lab(hair[0] + (5 if light else 11), 1.15), 'gloss': lab(hair[0] + (22 if light else 38), 1.9)}
    race = {k: 0.9 if k == a.ancestry else 0.05 for k in ('caucasian', 'asian', 'african')}
    entry = {
        'about': a.about, 'derived': 'tools/person_entry.py', 'base': a.sex, 'face': face, 'height': height, 'sculpt': SCULPT[a.sex], 'wear': wear, 'hair': cut, 'pose': 'relaxed',
        'look': {'lids': 0.03, 'cloth': cloth, 'eyes': {'iris': '#' + to_hex(iris), 'rim': '#' + to_hex([iris[0] * 0.42, iris[1] * 0.5, iris[2] * 0.45]), 'white': '#beb3a9'}, 'brow': '#' + to_hex(brow), 'hair': colours},
        'skin': {'source': photo, 'tone': to_hex(tone), **{k: to_hex(follow(people.values(), tone, k)) for k in ('nails', 'rim')}, 'lips': to_hex(tone + lips), 'scalp': to_hex([max(4, hair[0] * 0.62), hair[1] * 0.7, hair[2] * 0.7]), **SKIN[a.sex]},
        # MakeHuman's age: 0.5 is 25 years, 1 is 90
        'macro': {'age': round(0.5 + (a.age - 25) / 130, 3), 'muscle': muscle, 'weight': weight, 'race': race}, 'targets': {}}
    entry.update({k: record[k] for k in ('home', 'taste', 'draw')})
    # one line of its own at the end: the rest of the file is laid out by hand
    line, text = f'  {json.dumps(a.id)}: {json.dumps(entry, ensure_ascii=False)}', FILE.read_text(encoding='utf-8')
    old = re.search(rf'^  {re.escape(json.dumps(a.id))}: .*?(,?)$', text, re.M)
    if old and 'derived' not in people[a.id]:
        raise SystemExit(f'{a.id} was made by hand: not overwritten')
    text = text[:old.start()] + line + old[1] + text[old.end():] if old else re.sub(r'\n }\s*\n}\s*$', lambda _: ',\n' + line + '\n }\n}\n', text)
    json.loads(text)
    FILE.write_text(text, encoding='utf-8', newline='\n')
    print(cut, wear, height, muscle, weight)


if __name__ == '__main__':
    main()

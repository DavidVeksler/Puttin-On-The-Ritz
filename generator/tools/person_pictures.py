"""The four reference pictures of an invented person, made and chosen without a hand on them.

  python tools/person_pictures.py <id> "<who>" --hair "<hair in the pictures>" [--seed 1] [--out <refs folder>]
Runs in the charbaby environment (mediapipe), Krea 2 Turbo through the image-to-3d lab's Forge helpers. Makes contact sheets of one person until one of them measures
well (every view there, turned the right way, the same face in each), cuts it, redraws the panels at 1536 px and measures those again; a panel in which no
face is found, or one turned the wrong way, is drawn again with another seed. Nothing is ever edited. Writes <out>/<id>/{front,three_quarter_left,three_quarter_right,back}.png and,
beside the folder, <id>.json: prompts, seeds and measurements.
"""
import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import krea  # noqa: E402
import settings  # noqa: E402

SHEET = ('Character turnaround reference sheet of one person, the same person in every panel: {who}. Exactly five head-and-shoulders photographs side by side in one row at the '
         'same scale, all different: 1. front view, facing the camera. 2. three-quarter view, the head turned 45 degrees with the nose pointing towards the left edge of the picture, '
         'both eyes visible. 3. three-quarter view, the head turned 45 degrees with the nose pointing towards the right edge of the picture, both eyes visible. 4. full side profile '
         'with the nose pointing towards the left edge of the picture, one eye visible. 5. back of the head. Neutral relaxed expression, mouth closed, eyes open looking '
         'straight ahead relative to the head. {hair}. Plain charcoal crew-neck T-shirt. Plain flat light grey background. Soft even light from all sides, no cast shadows, no shine '
         'on the skin. Real photograph, natural skin with visible pores, sharp focus, no text, no labels, no retouching.')
PANEL = ('Head-and-shoulders photograph of {who}, {view}. Neutral relaxed expression, mouth closed. {hair}. Plain charcoal crew-neck T-shirt. Plain flat light grey background. '
         'Soft even light from all sides, no cast shadows, no shine on the skin. Real photograph, natural skin with visible pores, sharp focus, no text, no retouching.')
BACK = ('Photograph of the back of the head and neck of {who}, seen from directly behind. {hair}. Ears visible from behind. Plain charcoal crew-neck T-shirt. Plain flat light '
        'grey background. Soft even light, no shadows. Real photograph, sharp focus.')
# the words for a view, and the turn of the head it should measure (degrees, nose to the picture's left negative)
VIEWS = {'front': ('front view', (-12, 12)), 'three_quarter_left': ('three-quarter view with the nose pointing towards the left edge of the picture', (-62, -14)),
         'three_quarter_right': ('three-quarter view with the nose pointing towards the right edge of the picture', (14, 62)),
         'back': ('back of the head', None)}
# The sheet still shows a side view, which keeps the other views apart, but it is not used: no face is found in a full profile, and one redrawn until it can be read is not a
# profile any more and pulls the whole fit apart (landmark loss 0.0144 with it, 0.0049 without).
COMMON = {'negative_prompt': '', 'cfg_scale': 1.0, 'sampler_name': 'Euler', 'scheduler': 'Simple', 'override_settings_restore_afterwards': True}
SAME = 0.055                 # how far the landmark shapes of two views may lie apart and still be one person (share of the face's size)


class Faces:
    def __init__(self):
        model = str(settings.landmarker())
        self.finder = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=model), output_facial_transformation_matrixes=True, output_face_blendshapes=True))

    def __call__(self, image):
        """None, or the turn of the head (degrees), the landmarks with the turn taken out (mean 0, size 1), and how open the mouth is."""
        found = self.finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(image.convert('RGB')).copy()))
        if not found.face_landmarks:
            return None
        turn = np.array(found.facial_transformation_matrixes[0])[:3, :3]
        turn = turn / np.linalg.norm(turn, axis=0)
        p = np.array([[q.x * image.width, -q.y * image.height, -q.z * image.width] for q in found.face_landmarks[0][:468]])
        p -= p.mean(0)
        flat = p @ turn
        opened = next(b.score for b in found.face_blendshapes[0] if b.category_name == 'jawOpen')
        return {'turn': float(np.degrees(np.arctan2(turn[0, 2], turn[2, 2]))), 'shape': flat / np.sqrt((flat ** 2).sum(1).mean()), 'open': float(opened)}


def apart(a, b):
    """The distance of two landmark shapes after the best turn and size, across the picture only: the depth is the model's guess."""
    u, d, v = np.linalg.svd(a['shape'].T @ b['shape'])
    fit = a['shape'] @ (u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v)
    return float(np.sqrt(((fit - b['shape'])[:, :2] ** 2).sum(1).mean()))


def panels(sheet):
    """The people of a contact sheet as squares, left to right: cut half way between heads, squared by repeating the panel's own edge pixels."""
    a = np.asarray(sheet).astype(float)
    h, w = a.shape[:2]
    ground = np.median(a[: h // 40], axis=(0, 1))
    figure = np.abs(a - ground).max(2) > 38
    heads = figure[int(h * 0.08):int(h * 0.45)].mean(0) > 0.10
    edges = np.flatnonzero(np.diff(np.r_[0, heads.astype(int), 0]))
    runs = [(x, y) for x, y in edges.reshape(-1, 2) if y - x > w * 0.05]
    if len(runs) < 5:
        return []
    cuts = [0, *[(a_[1] + b_[0]) // 2 for a_, b_ in zip(runs, runs[1:])], w]
    # head and neck: from a little above the highest head to twice as far as heads are wide
    top = max(0, int(np.flatnonzero(figure.any(1))[0]) - h // 30)
    size = min(h - top, int(np.median([y - x for x, y in runs]) * 1.75))
    out = []
    for (x, y), left, right in zip(runs, cuts, cuts[1:]):
        middle = (x + y) // 2
        x0, x1 = max(left + 2, middle - size // 2), min(right - 2, middle + size // 2)
        piece = np.asarray(sheet)[top:top + size, x0:x1]
        out.append(Image.fromarray(np.pad(piece, ((0, 0), (size // 2 - (middle - x0), size - piece.shape[1] - (size // 2 - (middle - x0))), (0, 0)), mode='edge')))
    return out


def skin_share(image):
    a = np.asarray(image.convert('RGB')).astype(float)
    return float(((a[..., 0] > a[..., 2] * 1.18) & (a[..., 0] > 70)).mean())


def choose(sheet, faces):
    """The panel for each view and the sheet's score (lower is better), or the reason why it will not do."""
    cut = panels(sheet)
    if not cut:
        return None, 'fewer than five people found'
    big = [p.resize((1024, 1024), Image.LANCZOS) for p in cut]
    seen = [faces(p) for p in big]
    pick, taken = {}, set()
    for view, want in (('front', 0), ('three_quarter_left', -35), ('three_quarter_right', 35)):
        low, high = VIEWS[view][1]
        fit = [i for i, f in enumerate(seen) if f and i not in taken and low <= f['turn'] <= high]
        if not fit:
            return None, f'no {view} (turns {[round(f["turn"]) if f else None for f in seen]})'
        pick[view] = min(fit, key=lambda i: abs(seen[i]['turn'] - want))
        taken.add(pick[view])
    rest = [i for i in range(len(cut)) if i not in taken]
    blind = [i for i in rest if not seen[i]]
    if not blind:
        return None, 'no back view'
    # nobody's face is found from behind, and hardly ever in full profile: the back is the one that shows least skin
    pick['back'] = min(blind, key=lambda i: skin_share(cut[i]))
    gaps = [apart(seen[pick['front']], seen[pick[v]]) for v in ('three_quarter_left', 'three_quarter_right')]
    opened = max(seen[pick[v]]['open'] for v in ('front', 'three_quarter_left', 'three_quarter_right'))
    score = max(gaps) + 0.5 * max(0, opened - 0.05)
    return {v: cut[i] for v, i in pick.items()}, {'score': round(score, 4), 'apart': [round(g, 4) for g in gaps], 'open': round(opened, 3), 'turns': {v: round(seen[i]['turn']) if seen[i] else None for v, i in pick.items()}}


def draw(path, body):
    return Image.open(io.BytesIO(base64.b64decode(krea.call(path, {**COMMON, **body})['images'][0]))).convert('RGB')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('id')
    ap.add_argument('who')
    ap.add_argument('--hair', required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--sheets', type=int, default=8, help='at most this many contact sheets')
    ap.add_argument('--good', type=float, default=SAME * 0.86, help='stop at the first sheet this good')
    ap.add_argument('--out', type=Path, default=settings.PICTURES)
    a = ap.parse_args()
    words, faces, note = {'who': a.who, 'hair': a.hair}, Faces(), {'seconds': {}}
    keep = a.out / '_work' / a.id
    keep.mkdir(parents=True, exist_ok=True)
    COMMON['override_settings'] = krea.settings()
    t, best = time.time(), None
    for seed in range(a.seed, a.seed + a.sheets):
        file = keep / f'sheet-{seed}.png'
        if not file.exists():
            draw('/sdapi/v1/txt2img', {'prompt': SHEET.format(**words), 'seed': seed, 'steps': 8, 'width': 2560, 'height': 768}).save(file)
        cut, how = choose(Image.open(file).convert('RGB'), faces)
        print(f'sheet {seed}:', how, f'{time.time() - t:.0f} s', flush=True)
        if cut and (best is None or how['score'] < best[2]['score']):
            best = (seed, cut, how)
        if best and seed > a.seed + 1 and best[2]['score'] < a.good:
            break
    if not best or best[2]['score'] > SAME:
        sys.exit('no sheet shows one person well enough: try another --seed')
    seed, cut, how = best
    note.update(prompt=SHEET.format(**words), seed=seed, sheet=how)
    note['seconds']['sheets'] = round(time.time() - t)
    t, out, drawn = time.time(), a.out / a.id, {}
    out.mkdir(parents=True, exist_ok=True)
    front = None
    for view, (say, turn) in VIEWS.items():
        cut[view].save(keep / f'panel-{view}.png')
        buffer = io.BytesIO()
        cut[view].resize((1536, 1536), Image.LANCZOS).save(buffer, 'PNG')
        # the face views keep their pores only at 0.30; at that strength a back view grows a face
        strength, prompt = (0.16, BACK.format(**words)) if view == 'back' else (0.30, PANEL.format(**words, view=say))
        for go in range(7, 13):
            image = draw('/sdapi/v1/img2img', {'prompt': prompt, 'seed': go, 'steps': 24, 'width': 1536, 'height': 1536, 'denoising_strength': strength, 'resize_mode': 0,
                                              'init_images': [base64.b64encode(buffer.getvalue()).decode()]})
            f = faces(image)
            gap = apart(front, f) if f and front else 0
            ok = f is None if view == 'back' else f is not None and turn[0] <= f['turn'] <= turn[1] and f['open'] < 0.2 and gap < SAME
            drawn[view] = {'seed': go, 'denoise': strength, 'turn': f and round(f['turn']), 'apart': round(gap, 4), 'ok': bool(ok)}
            print(view, drawn[view], f'{time.time() - t:.0f} s', flush=True)
            if ok:
                break
        else:
            sys.exit(f'{view}: six redraws and none will do')
        front = f if view == 'front' else front
        image.save(out / f'{view}.png')
    note.update(redraw=drawn)
    note['seconds']['redraw'] = round(time.time() - t)
    (a.out / f'{a.id}.json').write_text(json.dumps(note, indent=1) + '\n', encoding='utf-8')
    row = Image.new('RGB', (512 * len(VIEWS), 512))
    for k, view in enumerate(VIEWS):
        row.paste(Image.open(out / f'{view}.png').resize((512, 512), Image.LANCZOS), (512 * k, 0))
    row.save(keep / 'chosen.jpg', quality=92)


if __name__ == '__main__':
    main()

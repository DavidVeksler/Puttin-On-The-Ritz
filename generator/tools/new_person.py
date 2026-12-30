"""A new character from one line of description (README.md).

  python tools/new_person.py <id> --who "a Korean man, 35 years old" --sex male --age 35 --ancestry asian [--from pictures|head|import|entry|body] [--to ...] [--seed 1]
      [--height 1.76] [--hair short] [--wear soft-jacket]
Pictures (Krea 2 through Forge, GPU) -> head (charbaby, GPU) -> face source -> entry in assets/human-characters.json -> body, clothes, hair and maps (Blender and Python, CPU).
Any step that fails its own check stops the run; `--from` goes on from a step after a repair. Log and seconds per step: cache/new-person-<id>.log and .json."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import adults
import check_run
import settings
from settings import CACHE, HEADS, PICTURES, ROOT

HERE = Path(__file__).resolve().parent
STEPS = ('pictures', 'head', 'import', 'entry', 'body')
# How the hair is worn in the pictures: the fit needs hairline, ears and jaw. Our own cut goes on later, in the colour of this one.
PICTURE_HAIR = {'male': 'Short neat straight hair brushed up off the forehead, short at the sides, forehead, hairline, ears and jaw fully visible',
                'female': 'Hair tied back tightly in a low bun, hairline, ears and jaw fully visible'}
CURLY = {'male': 'Very short tightly curled hair, forehead, hairline, ears and jaw fully visible', 'female': 'Tightly curled hair drawn back in a low bun, hairline, ears and jaw fully visible'}
PLAIN = {'male': 'natural brows, clean-shaven', 'female': 'natural brows, no make-up'}
MODELS = {'pictures': 'krea/Krea-2-Turbo', 'normals': 'prs-eth/marigold-normals-v1-1@09cfdd25', 'light removal': 'huawei-bayerlab/marigold-v2-0@cdf9810f on Qwen/Qwen-Image-Edit-2509@d3968ef9',
          'appearance': 'prs-eth/marigold-iid-appearance-v1-1@e7280a0a'}


def run(cmd, log, **more):
    with open(log, 'a', encoding='utf-8') as out:
        if subprocess.run([str(c) for c in cmd], stdout=out, stderr=subprocess.STDOUT, **more).returncode:
            print('\n'.join(Path(log).read_text(encoding='utf-8', errors='replace').splitlines()[-25:]))
            sys.exit(f'stopped: {log}')


def main():
    sys.stdout.reconfigure(errors='replace')
    ap = argparse.ArgumentParser()
    ap.add_argument('id')
    ap.add_argument('--who', required=True, help='an invented adult: never a real person, never a celebrity')
    ap.add_argument('--sex', choices=('male', 'female'), required=True)
    ap.add_argument('--age', type=float, required=True)
    ap.add_argument('--ancestry', choices=('african', 'asian', 'caucasian'), required=True)
    ap.add_argument('--seed', type=int, default=6101)
    ap.add_argument('--from', dest='start', choices=STEPS, default='pictures')
    ap.add_argument('--to', dest='stop', choices=STEPS, default='body')
    for key in ('height', 'hair', 'wear', 'avoid'):
        ap.add_argument('--' + key)
    a = ap.parse_args()
    if not re.fullmatch(r'[a-z][a-z0-9-]*', a.id):
        sys.exit('an id is small letters, digits and hyphens')
    if a.age < adults.ADULT:
        sys.exit('this generator makes adults only')
    todo = [s for s in STEPS if STEPS.index(a.start) <= STEPS.index(s) <= STEPS.index(a.stop)]
    if not todo:
        sys.exit('--to lies before --from')
    # Everything the chosen steps need, asked for now and not after an hour.
    charbaby = python = None
    if set(todo) - {'body'}:
        charbaby, python = settings.charbaby(), settings.charbaby_python()
    env = {**os.environ, 'PYTHONUTF8': '1'}
    if 'head' in todo:
        env['CHARBABY_BLENDER'] = str(settings.need('CHARBABY_BLENDER', 'the Blender 5.3 that charbaby uses'))
        if os.environ.get('CHARBABY_BLENDER_USER'):
            env['BLENDER_USER_RESOURCES'] = str(settings.need('CHARBABY_BLENDER_USER', 'its profile folder'))
        env['PATH'] = f'{python.parent}{os.pathsep}{env["PATH"]}'
    CACHE.mkdir(exist_ok=True)
    book, log = CACHE / f'new-person-{a.id}.json', CACHE / f'new-person-{a.id}.log'
    log.unlink(missing_ok=True)
    seconds = json.loads(book.read_text()) if book.exists() else {}
    refs, project = PICTURES / a.id, HEADS / a.id

    def pictures():
        run([python, HERE / 'person_pictures.py', a.id, f'{a.who}, {PLAIN[a.sex]}', '--hair', (CURLY if a.ancestry == 'african' else PICTURE_HAIR)[a.sex], '--seed', a.seed], log, env=env)

    def head():
        tool = python.parent / ('charbaby.exe' if os.name == 'nt' else 'charbaby')
        if not (project / 'recipe.json').exists():
            HEADS.mkdir(parents=True, exist_ok=True)
            run([tool, 'init', project, refs, '--name', a.id], log, env=env, cwd=charbaby)
        recipe = json.loads((project / 'recipe.json').read_text(encoding='utf-8'))
        race = {k: 0.9 if k == a.ancestry else 0.05 for k in ('african', 'caucasian', 'asian')}
        recipe['base']['phenotype'].update(gender=float(a.sex == 'male'), age=round(0.5 + (a.age - 25) / 130, 3), muscle=0.5, weight=0.5, race=race)
        recipe['skin']['enable_dynamic_wrinkles'] = False                    # maps we do not take over; the colours come out the same
        (project / 'recipe.json').write_text(json.dumps(recipe, indent=2), encoding='utf-8')
        for stage in ('ingest', 'base', 'fit_face', 'skin'):
            t = time.time()
            run([tool, 'build', project, '--from', stage, '--to', stage, '--pipe', 'deterministic'], log, env=env, cwd=charbaby)
            if stage == 'fit_face':                     # before the longest step, not after it; check_run.py has the limit
                misfit = [p for p in check_run.problems(project, charbaby) if 'does not fit' in p]
                if misfit:
                    sys.exit(f'{misfit[0]}. Try another --seed')
            seconds['head: ' + stage] = round(time.time() - t)
            print(f'  {stage} {seconds["head: " + stage]} s', flush=True)

    def take():
        made = json.loads((PICTURES / f'{a.id}.json').read_text(encoding='utf-8'))
        note = CACHE / f'note-{a.id}.json'
        note.write_text(json.dumps({'about': f'An invented person: {a.who}. No real person\'s likeness.', 'prompt': made['prompt'], 'seed': made['seed'], 'sheet': made['sheet'], 'redraw': made['redraw'],
                                    'models': MODELS}), encoding='utf-8')
        run([sys.executable, HERE / 'import_face.py', project, a.id, '--charbaby', charbaby, '--note', note], log)
        run([sys.executable, HERE / 'face_looks.py', a.id], log)

    def entry():
        more = [x for key in ('height', 'hair', 'wear', 'avoid') if getattr(a, key) for x in ('--' + key, getattr(a, key))]
        run([python, HERE / 'person_entry.py', a.id, '--pictures', refs, '--sex', a.sex, '--age', a.age, '--ancestry', a.ancestry, '--about', f'{a.who}.', *more], log, env=env)

    def body():
        run(['pwsh', '-NoProfile', '-File', ROOT / 'build.ps1', '-Only', a.id, '-Foundation'], log, cwd=ROOT)

    for step, work in zip(STEPS, (pictures, head, take, entry, body)):
        if step in todo:
            t = time.time()
            print(step, flush=True)
            work()
            seconds[step] = round(time.time() - t)
            book.write_text(json.dumps(seconds, indent=1))
            print(f'{step} done, {seconds[step]} s', flush=True)
    print(f'total {sum(seconds.get(s, 0) for s in STEPS) / 60:.1f} min')


if __name__ == '__main__':
    main()

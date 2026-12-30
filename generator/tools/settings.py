"""Where the outside programs of the first two steps are. Everything comes from the environment (README.md "Set up"); nothing is guessed from a home folder."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'cache'
PICTURES = CACHE / 'pictures'                # <id>/front.png and so on, and <id>.json: how they were drawn
HEADS = CACHE / 'heads'                      # one charbaby project a person


def need(name, what, kind='any'):
    value = os.environ.get(name)
    if not value:
        sys.exit(f'Set {name} to {what} (README.md "Set up")')
    path = Path(value).expanduser().resolve()
    if not path.exists():
        sys.exit(f'{name}: {path} does not exist')
    return path


def charbaby():
    return need('CHARBABY_DIR', 'your charbaby checkout')


def charbaby_python():
    # not resolved: a virtual environment's python may be a link to the system's
    need('CHARBABY_PYTHON', "the python of charbaby's environment")
    return Path(os.environ['CHARBABY_PYTHON']).expanduser().absolute()


def landmarker():
    return charbaby() / 'assets' / 'face_landmarker.task'

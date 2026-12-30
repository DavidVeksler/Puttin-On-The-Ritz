"""Which clothes a person wears, and in which colours: by activity, tested fit and taste, settled by a stored number. Never by the name.
The home rotor's colour comes from assets/design-tokens.json and goes to the pieces the outfit names in `carries`."""
import colorsys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKENS = json.loads((ROOT / 'assets/design-tokens.json').read_text(encoding='utf-8'))
HOMES = dict(zip(('tsiolkovsky', 'noordung', 'bernal', 'oneill'), TOKENS['rotorColours']), ehricke=TOKENS['industrialRotorColour'])
# For somebody whose home is not known: neutrals, and one muted colour of their own.
MUTED = ('#7d5566', '#6d7f63', '#4f6b6a', '#8a6a4a', '#5a6480', '#8a4b3c')
SLOTS = ('top', 'bottom', 'shoes', 'inner')
PLAIN = ('#ddd5c4', '#493d39', '#70493b', '#c3c2ba')          # ivory, cocoa, chestnut, pearl: for an outfit that names no colours of its own


def darker(hexed, by=0.82):
    r, g, b = (int(hexed[i:i + 2], 16) / 255 for i in (1, 3, 5))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return '#' + ''.join(f'{round(v * 255):02x}' for v in colorsys.hls_to_rgb(h, l * by, s))


def fits(outfit):
    """The bodies it has been tried on and passed; an outfit from before the redesign says who may wear it instead."""
    return outfit.get('fits') or {'both': ('male', 'female'), 'male': ('male',), 'female': ('female',)}.get(outfit.get('for'), ())


def choose(outfits, person):
    """The outfit for a record of `base`, `activity`, `taste` and `draw`; None when nothing fits."""
    want = set(person.get('taste', ()))
    ready = {n: o for n, o in outfits.items() if person['base'] in fits(o) and person.get('activity', 'everyday') in o.get('activity', ['everyday'])}
    if not ready:
        return None
    best = max(len(want & set(o.get('taste', ()))) for o in ready.values())
    names = sorted(n for n, o in ready.items() if len(want & set(o.get('taste', ()))) == best)
    return names[person['draw'] % len(names)]


def cloth(outfit, person):
    """`look.cloth` for this person in this outfit."""
    home = person.get('home', 'unknown')
    colour = HOMES.get(home) or MUTED[person.get('draw', 0) % len(MUTED)]
    carries = outfit.get('carries', ['top'])
    base = outfit.get('colors', PLAIN)
    colors = [colour if slot in carries else (PLAIN[i] if base[i] == 'home' else base[i]) for i, slot in enumerate(SLOTS)]
    return {'colors': colors, 'thread': darker(colors[0]), 'threads': 4200, 'relief': 0.12, 'roughness': 0.84, 'fuzz': 0.1, 'sheer': 0.0, **({'fabrics': outfit['fabrics']} if 'fabrics' in outfit else {})}

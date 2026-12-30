"""Hair as shared cuts. A cut is combed once on the mean skull; src/hair-cut.ts moves it on to a person's own, so a person brings only the shape of their skull.
  python tools/hair.py cut <name>...     out/shared/<name>.json, a cut of the table CUTS
  python tools/hair.py ponytail <person>   out/shared/ponytail.json, on the guides that move that person's hair
  python tools/hair.py sheets            out/shared/strands.png and coils.png, the strand sheets
  python tools/hair.py skull <person>...  out/<person>/skull.json"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]; AZ, EL = 72, 37          # grid of the skull: azimuth from the face to the person's left, elevation -45..90 degrees
MIDDLE = np.array([0, .088, .040])                                    # of the head, from between the eyes (x to the person's left, y back, z up)
rad = np.radians
def dirs(a, e): return np.stack([np.sin(a)*np.cos(e), -np.cos(a)*np.cos(e), np.sin(e)], -1)
def skull(who):
    f = np.load(ROOT/f'inputs/people/{who}/fit.npz', allow_pickle=False); eyes = np.array(json.loads((ROOT/f'out/{who}/eyes.json').read_text())['eyes'])[:, :3].mean(0)
    return skull_of(f['verts']-eyes-MIDDLE, f['region_labels'])
def skull_of(q, labels):
    keep = (q[:, 2]+MIDDLE[2] > -.12) & ((labels != 8) | (np.abs(q[:, 0]) < .069)) & (np.hypot(q[:, 0], q[:, 1]) < .125) & ((q[:, 2] > -.085) | (np.hypot(q[:, 0], q[:, 1]) < .085)); V = q[keep]; r = np.linalg.norm(V, axis=1); d = V/r[:, None]; tree = cKDTree(d)
    a, e = np.meshgrid(np.arange(AZ)*2*np.pi/AZ, np.linspace(rad(-45), rad(90), EL)); g = dirs(a, e).reshape(-1, 3); out = []
    for q in g:
        for s in (6, 9, 14, 25, 40):
            i = tree.query_ball_point(q, 2*np.sin(rad(s)/2))
            if len(i) >= 6: break
        i = np.array(i); i = i[r[i] > np.percentile(r[i], 85)-.010]; w = np.exp(-(np.linalg.norm(d[i]-q, axis=1)/rad(s/2))**2)+1e-9; out.append((r[i]*w).sum()/w.sum())
    R = np.array(out).reshape(EL, AZ); p = np.pad(R, ((1, 1), (3, 3)), 'wrap'); p[0], p[-1] = p[1], p[-2]; R = cv2.GaussianBlur(p, (0, 0), .8)[1:-1, 3:-3]
    # hair hangs from the widest part of the head: below it nothing stands further out
    c = np.cos(np.linspace(rad(-45), rad(90), EL)); at = int(np.argmin(np.abs(np.linspace(-45, 90, EL)+4))); return np.where(np.arange(EL)[:, None] < at, np.minimum(R, R[at]*c[at]/np.maximum(c, .3)[:, None]), R)
def radius(R, d):
    a = (np.arctan2(d[..., 0], -d[..., 1])/(2*np.pi)*AZ) % AZ; e = np.clip((np.arcsin(np.clip(d[..., 2], -1, 1))-rad(-45))/rad(135)*(EL-1), 0, EL-1.001)
    i, j = np.floor(a).astype(int) % AZ, np.floor(e).astype(int); u, v = a-np.floor(a), e-j; k = (i+1) % AZ
    return (R[j, i]*(1-u)+R[j, k]*u)*(1-v)+(R[j+1, i]*(1-u)+R[j+1, k]*u)*v
SIDE = -4                                                             # degrees: below this the head narrows and hair hangs from its widest part
AT = int(np.argmin(np.abs(np.linspace(-45, 90, EL)-SIDE)))
turn = lambda a: np.degrees(np.abs((a+np.pi) % (2*np.pi)-np.pi))      # degrees from the face
along = lambda table, a: np.interp(turn(a), *np.array(table).T)-MIDDLE[2]
wander = lambda a: .0022*np.sin(9*a+1)+.0018*np.sin(23*a+2)+.0012*np.sin(41*a)      # the root line wanders by some millimetres
az_of = lambda p: np.arctan2(p[..., 0], -p[..., 1])
HAIRLINE = [(0, .062), (25, .061), (42, .050), (54, .028), (66, .008), (78, -.006), (86, .004), (96, .014), (103, .000), (110, -.026), (120, -.044), (145, -.056), (180, -.064)]      # degrees from the face, height over the eyes
HIGH = [(0, .070), (20, .070), (36, .063), (48, .044), (58, .022), (68, .004), (78, -.012), (86, .002), (96, .014), (103, -.001), (110, -.027), (120, -.044), (145, -.054), (180, -.060)]
TEMPLE = [(42, .055), (48, .029), (54, .009), (60, -.011), (66, -.014), (74, -.007), (88, -.006)]      # where the short hair painted on the shared scalp ends in front of the ear
EARS = [(0, .030), (35, .026), (55, .010), (72, -.014), (84, .000), (98, .004), (105, -.016), (113, -.044), (128, -.062), (180, -.072)]
# A cut: `part` from the hairline to the crown; `comb` the way hair lies on the long side, the short side and low down (x to the person's left, y back, z up); `length` on the sides and on top; `stop` where the
# scissors stop; `lift` of the hair over the scalp on the sides and on top, and at the front; `layers` of cards: count, half width, share of the lift, share of the length.
CUTS = {
    'bob': dict(hairline=HAIRLINE, part=((.014, -.112, .040), (.006, .042, .098)), long=(-.10, .42, -.10), short=(.10, .42, -.10), low=(0, .20, -1.0), length=(.30, .30), stop=[(0, -.112), (70, -.112), (110, -.106), (180, -.100)], trim=.0035,
                lift=(.011, .009), front=0, hang=True, curl=.16, wave=.06, rows=11, layers=((240, .0095, .30, 1.0), (350, .0072, .70, 1.0), (260, .0050, 1.0, 1.0), (60, .0018, 1.12, 1.0)), sheet='strands', undercoat=.0012, short_ends=.35),
    'parted': dict(hairline=HIGH, part=((.037, -.112, .040), (.012, .044, .096)), long=(-1.15, .95, .10), short=(.10, .75, -.55), low=(0, .60, -1.0), length=(.024, .078), stop=EARS, trim=.004,
                   lift=(.0055, .0100), front=.011, hang=False, curl=0, wave=.07, rows=8, layers=((330, .0075, .30, .85), (460, .0052, .70, 1.0), (420, .0036, 1.0, 1.0), (200, .0018, 1.10, 1.0)), sheet='strands', undercoat=.0012, short_ends=.8),
    'short': dict(hairline=HAIRLINE, temple=170, part=((.010, .030, .100), (.008, .044, .098)), long=(-.42, -.10, .55), short=(-.42, -.10, .55), low=(0, .30, -1.0), length=(.011, .050), stop=EARS, trim=.003, sides=.45,
                  lift=(.0026, .0135), front=.014, hang=False, curl=0, wave=.12, rows=8, layers=((420, .0062, .30, .85), (640, .0044, .70, 1.0), (620, .0031, 1.0, 1.0), (260, .0016, 1.12, 1.0)), sheet='strands', undercoat=.0010, short_ends=.8),
    'crop': dict(hairline=HIGH, part=((.010, .030, .100), (.008, .044, .098)), long=(-.10, -.10, .3), short=(-.10, -.10, .3), low=(0, .25, -1.0), length=(.008, .019), stop=EARS, trim=.002, sides=.5,
                 lift=(.0022, .0062), front=.002, hang=False, curl=0, wave=.16, rows=5, layers=((620, .0055, .30, .85), (900, .0040, .70, 1.0), (900, .0028, 1.0, 1.0), (300, .0016, 1.12, 1.0)), sheet='strands', undercoat=.0010, short_ends=.9, sheen=.3),
    'tight': dict(hairline=HAIRLINE, puff=(.0030, .0105), tufts=((1500, .0046, .55), (2000, .0036, .90), (900, .0026, 1.08)), rows=4, sheet='coils', undercoat=.55, short_ends=.6),
    'long': dict(hairline=HAIRLINE, part=((.010, -.112, .040), (.004, .042, .098)), long=(-.10, .42, -.10), short=(.10, .42, -.10), low=(0, .20, -1.0), length=(.44, .46), stop=[(0, -.34), (180, -.36)], trim=.010,
                 lift=(.011, .009), front=0, hang=True, curl=.05, wave=.06, rows=20, layers=((260, .0095, .30, .92), (380, .0072, .70, 1.0), (300, .0050, 1.0, .97)), sheet='strands', undercoat=.0012, short_ends=.6, drape=dict(gap=.003, front=62)),
    'coils': dict(hairline=HAIRLINE, puff=(.013, .026), tufts=((800, .0068, .60), (1050, .0054, .95), (520, .0036, 1.10)), rows=5, sheet='coils', undercoat=.55, short_ends=.5),
}
CUTS['waves'] = dict(CUTS['long'], lift=(.013, .012), rows=26, drape=dict(gap=.004, front=84, wave=(.0100, .135, .6)))
CUTS['curls'] = dict(CUTS['long'], length=(.38, .40), stop=[(0, -.29), (180, -.30)], lift=(.015, .015), rows=44, layers=((240, .0088, .30, .92), (330, .0066, .70, 1.0), (300, .0046, 1.0, .97), (100, .0018, 1.12, 1.0)), drape=dict(gap=.004, front=88, wave=(.0095, .060, .1), loose=(.0115, .082)))
CUTS['lob'] = dict(CUTS['long'], length=(.32, .33), stop=[(0, -.205), (180, -.205)], trim=.005, rows=15, drape=dict(gap=.003, front=52))
def roots_of(rng, R, count, table, near=None):
    """Evenly spread points of the hairy scalp."""
    q = rng.normal(size=(30000, 3)); q /= np.linalg.norm(q, axis=1, keepdims=True); p = q*radius(R, q)[:, None]; q = q[p[:, 2] > along(table, az_of(p))+wander(az_of(p))]; got = np.zeros((0, 3)); gap = np.cos(np.sqrt(4*np.pi*.45/count)*.78)
    for d in q:
        if len(got) >= count: break
        if not len(got) or (got@d).max() < gap: got = np.vstack([got, d])
    return got

def straight(c, R, rng):
    p0, p1 = (np.array(x) for x in c['part']); axis = (p1-p0)/((p1-p0)@(p1-p0)); H = R[AT]*np.cos(rad(np.linspace(-45, 90, EL)[AT])); cards = []; N = c['rows']; wide = lambda a: np.interp((a/(2*np.pi)*AZ) % AZ, np.arange(AZ+1), np.r_[H, H[0]])
    def comb(x):
        t = np.clip((x-p0)@axis, 0, 1); near = p0+t*(p1-p0); away = x-near; d = np.linalg.norm(away); away /= d+1e-6; top = np.clip(x[2]/.075, 0, 1); front = np.clip(-x[1]/.07+.35, 0, 1); a = turn(az_of(x))
        g = away*1.0+np.array(c['long'] if x[0] < near[0] else c['short'])*(front*.6+.4)*top+np.array(c['low'])*(1-top)
        g = g+np.cross(x/np.linalg.norm(x), away)*.9*np.exp(-(np.linalg.norm(x-p1)/.022)**2)                   # the whorl
        if c['hang'] and not c.get('swept'):                                                                                    # a curtain: along the hairline to the temple before it falls
            w = np.clip((75-a)/14, 0, 1)*np.clip((.052-x[2])/.022, 0, 1); s = np.sign(x[0]-near[0]) if abs(x[0]) < .02 else np.sign(x[0]); u = np.array([-x[1], x[0], 0])/np.hypot(x[0], x[1])*s; g = g*(1-w)+(u+np.array([0, 0, -.38]))*w*max(1, np.linalg.norm(g))
        else:                                                                                            # swept: at the front it goes across and up, never on to the forehead
            w = np.clip((70-a)/18, 0, 1)*np.clip(1-(x[2]-along(c['hairline'], az_of(x)))/.034, 0, 1); s = -1 if x[0] < near[0] else 1; u = np.array([-x[1], x[0], 0])/np.hypot(x[0], x[1])*s; g = g*(1-w)+(u*.85+np.array([0, .3, .75]))*w*max(1, np.linalg.norm(g))
        return g+np.array([0, .8, .0])*np.clip((80-a)/25, 0, 1)*np.clip((.062-x[2])/.03, 0, 1)*(not c['hang'])      # off the face
    def lay(x, h):
        out = x/np.linalg.norm(x); a = az_of(x)
        if np.degrees(np.arcsin(out[2])) >= SIDE or not c['hang']: r = radius(R, out)+h; return out*r, out
        k = np.array([np.sin(a), -np.cos(a), 0]); return k*(wide(a)+h)+np.array([0, 0, x[2]]), k
    def grow(x0, length, lift, lean, phase):
        x, rows, way = x0, [], None
        for k in range(N):
            f = k/(N-1); h = .0008+lift*(1-np.exp(-5*f*max(1, length/.09)))*(1-.5*f**2.5*(not c['hang']))
            if c['hang']: ear = np.exp(-((turn(az_of(x))-98)/24)**2)*np.clip((.026-MIDDLE[2]-x[2])/.022, 0, 1); h += .011*ear-c['curl']*.06*np.clip(f-.72, 0, 1)**2*8*lift/.011
            if c['hang'] and turn(az_of(x)) < 63: x = np.array([x[0], x[1], max(x[2], along(c['hairline'], az_of(x))+.0045)])      # never down on to the forehead
            x, out = lay(x, max(h, .0008)); rows.append(x)
            g = comb(x); g = g-out*(g@out); g /= np.linalg.norm(g)+1e-9; g = g+np.cross(out, g)*(lean*(1-.6*f)+c['wave']*np.sin(phase+5*f)); g /= np.linalg.norm(g)
            if c['hang']: g = g*(1-(down := np.clip((.045-x[2])/.05, 0, 1)*np.clip((turn(az_of(x))-60)/13, 0, 1)))+np.array([0, 0, -1.])*down+np.cross(out, [0, 0, 1])*c['wave']*np.sin(phase+4*f)*down; g /= np.linalg.norm(g)
            way = g if way is None else way*.4+g*.6; x = x+way/np.linalg.norm(way)*length/(N-1)*(1 if not c['hang'] else .5+k/(N-2))
        return np.array(rows)
    for i, (count, half, high, share) in enumerate(c['layers']):
        roots = roots_of(rng, R, count, c['hairline'])
        extra = []                                                                                       # both sides of the parting and the crown are full
        line = min(1, np.linalg.norm(p1-p0)/.12)
        for t in rng.uniform(0, 1, int((45, 60, 45, 0)[i]*line)): extra.append(p0+(p1-p0)*t+np.array([rng.choice([-1, 1])*rng.uniform(.001, .007), 0, 0]))
        for _ in range((25, 35, 20, 0)[i]): extra.append(p1+np.r_[rng.normal(0, .007, 2), 0])
        for x in extra:
            x = x/np.linalg.norm(x); y = x*radius(R, x)
            if y[2] > along(c['hairline'], az_of(y)): roots = np.vstack([roots, x])
        for root in roots:
            x0 = root*radius(R, root); over = x0[2]-along(c['hairline'], az_of(x0)); up = np.clip(over/.075, 0, 1)**(1/c.get('sides', 1)); long = max(up**.8, np.clip((56-turn(az_of(x0)))/16, 0, 1)); full = share*(c['length'][0]+(c['length'][1]-c['length'][0])*long)*rng.uniform(.88, 1.08)
            quiff = c['front']*np.exp(-(turn(az_of(x0))/38)**2)*np.exp(-(over/.03)**2); lift = high*((c['lift'][0]*(1-up)+c['lift'][1]*up)+quiff)*rng.uniform(.8, 1.18); lift *= 1-.5*bool(c['hang'])*np.clip((60-turn(az_of(x0)))/15, 0, 1)*np.clip(1.6-over/.02, 0, 1); lean, phase, trim = rng.normal(0, .10), rng.uniform(0, 6.3), rng.normal(0, c['trim']); state = rng.bit_generator.state
            rows = grow(x0, full, lift, lean, phase)
            for _ in range(3):
                low = np.flatnonzero(rows[:, 2] < along(c['stop'], az_of(rows))+trim)
                if not len(low) or low[0] == N-1 and rows[-1, 2] > along(c['stop'], az_of(rows[-1]))+trim-.003: break
                full *= max(.2, (low[0]-.4)/(N-1)); rows = grow(x0, full, lift, lean, phase)
            cards.append((rows, half*rng.uniform(.82, 1.15), int(rng.integers(8)), rng.normal(0, .15), 1))
    if c['hang'] or c.get('temple'):                                                                     # the curtain goes behind the ear: fine hairs lie on the temple in front of it, combed back
        for i in range(c.get('temple', 300)):
            a = rng.choice([-1, 1])*rad(rng.uniform(43, 88)); low = along(TEMPLE, np.array(a))+wander(np.array(a))*.5; x = np.array([.082*np.sin(a), -.082*np.cos(a), low-.0035+rng.uniform(0, 1)**2*.036]); rows = []; reach = rng.uniform(.022, .036)*(1 if c['hang'] else .5); lift = rng.uniform(.0025, .0050); fall = rng.uniform(.25, .6)
            for k in range(N):
                out = x/np.linalg.norm(x); x = out*(radius(R, out)+.0012+lift*np.sin(np.pi*min(1, k/(N-1)*1.1))**.7); rows.append(x); g = np.array([-x[1], x[0], 0])/np.hypot(x[0], x[1])*np.sign(a)+np.array([0, 0, -fall*(k/(N-1)+.4)]); g -= out*(g@out); x = x+g/np.linalg.norm(g)*reach/(N-1)
            cards.append((np.array(rows), rng.uniform(.0022, .0042), int(rng.integers(8)), rng.normal(0, .12), 1))
    return cards

def coils(c, R, rng):
    """A puff: tufts that stand off the scalp and lie over one another every way, thinning to the hairline."""
    cards, N = [], c['rows']
    for count, half, high in c['tufts']:
        for root in roots_of(rng, R, count, c['hairline']):
            x0 = root*radius(R, root); over = x0[2]-along(c['hairline'], az_of(x0)); up = np.clip(over/.09, 0, 1); puff = (c['puff'][0]+(c['puff'][1]-c['puff'][0])*up**.7)*np.clip(.25+over/.022, 0, 1)*high; w = rng.normal(size=3); w -= root*(w@root); w /= np.linalg.norm(w)
            size = rng.uniform(.75, 1.25)*(.008+.36*puff)*(.55+.45*np.clip(over/.02, 0, 1)); bump = rng.normal(0, .0016); rows = []
            for k in range(N):
                f = k/(N-1); s = f-.5; p = x0+w*s*size*2+np.cross(root, w)*np.sin(f*3+w[0]*4)*size*.25; d = p/np.linalg.norm(p); rows.append(d*(radius(R, d)+max(.001, puff+bump)*(1-1.5*s*s)))
            cards.append((np.array(rows), half*(.55+.45*np.clip(over/.02, 0, 1))*rng.uniform(.8, 1.2), int(rng.integers(8)), rng.normal(0, .5), 0))
    return cards

def undercoat(c, R):
    """A closed layer just over the scalp: it closes the parting and fades out strand by strand at the hairline, so no painted scalp is needed."""
    A, E = 64, 12; pts, fade = [], []
    for j in range(E):
        for i in range(A):
            a = i*2*np.pi/A; low = 0.                                                                    # elevation where the hairline crosses this direction
            es = np.linspace(rad(-44), rad(80), 125); z = np.sin(es)*radius(R, dirs(np.full(125, a), es)); low = es[np.argmax(z > along(c['hairline'], np.array(a))-.002)]
            e = low+(rad(90)-low)*(j/(E-1))**1.35; d = dirs(np.array(a), np.array(e)); r = radius(R, d); over = d[2]*r-along(c['hairline'], np.array(a)); h = c['undercoat'] if c['undercoat'] < .1 else c['undercoat']*(c['puff'][0]+(c['puff'][1]-c['puff'][0])*np.clip(over/.09, 0, 1)**.7)*np.clip(over/.02, 0, 1)+.0008
            pts.append(d*(r+h)); fade.append(np.clip((over-wander(np.array(a)))/.018, 0, 1)*.5)
    return A, E, pts, fade

def cut(name):
    c = CUTS[name]; rng = np.random.default_rng(5); R = np.load(ROOT/'baseline/skull.npy'); cards = (coils if 'puff' in c else straight)(c, R, rng); A, E, pts, fade = undercoat(c, R); whole = lambda x: (np.array(x)*1e5).round().astype(int).reshape(-1).tolist(); (ROOT/'out/shared').mkdir(parents=True, exist_ok=True)
    text = json.dumps({'middle': MIDDLE.tolist(), 'side': SIDE, **({'drape': c['drape']} if 'drape' in c else {}), **({'sheen': c['sheen']} if 'sheen' in c else {}), 'sheet': c['sheet'], 'ends': c['short_ends'], 'mean': {'az': AZ, 'el': EL, 'mm10': (R*1e4).round().astype(int).reshape(-1).tolist()}, 'rows': c['rows'], 'points': whole([k[0] for k in cards]), 'half': [round(k[1]*1e5) for k in cards],
        'column': [k[2] for k in cards], 'twist': [round(k[3], 2) for k in cards], 'rooted': cards[0][4], 'coat': {'around': A, 'up': E, 'points': whole(pts), 'fade': [round(float(x), 2) for x in fade]}}, separators=(',', ':'))
    (ROOT/f'out/shared/{name}.json').write_text(text); print(name, 'cards', len(cards), 'triangles', len(cards)*(c['rows']-1)*2+A*(E-1)*2, f'{len(text)/1e6:.2f} MB')

def ponytail(who):
    """Hair tied back, on the guides that move it in the sim (assets/human-strands): not on the mean skull but where this person's own guides lie, in the figure's metres."""
    folder = ROOT/'baseline/assets/human-strands'; T, S = (json.loads((folder/f'{who}{x}.json').read_text()) for x in ('', '-scalp')); rng = np.random.default_rng(5); n = T['points']; base = json.loads((ROOT/'out/shared/bob.json').read_text())
    tail, scalp = np.array(T['rest']).reshape(-1, n, 3), np.array(S['rest']).reshape(-1, n, 3); group = np.array(T['group']); loose, tail = tail[group != 0], tail[group == 0]; head = np.array(S['middle']); line = tail.mean(0); f = np.linspace(0, 1, n); cards = []; unit = lambda v: v/(np.linalg.norm(v, axis=-1, keepdims=True)+1e-9)
    def mixed(lines, tris, count, by):
        t = np.array(tris).reshape(-1, 3); w = by(lines[t]); pick = rng.choice(len(t), count, p=w/w.sum()); b = rng.dirichlet((1, 1, 1), count); return np.einsum('ck,cknd->cnd', b, lines[t[pick]])
    area = lambda q: np.linalg.norm(np.cross(q[:, 1, 0]-q[:, 0, 0], q[:, 2, 0]-q[:, 0, 0]), axis=1)+1e-7
    for count, half, up in ((420, .0068, .0016), (620, .0050, .0028), (480, .0034, .0040), (90, .0011, .0056)):
        for p in mixed(scalp, S['triangles'], count, area): o = unit(p-head); cards.append((p+o*(.0008+up*rng.uniform(.6, 1.2)*np.sin(np.pi*np.clip(f*1.0+.06, 0, 1))**.6)[:, None], o, half*rng.uniform(.8, 1.2), 0, 1, rng.normal(0, .12)))
    edge = scalp[:S['edge']]; order = np.argsort(np.arctan2(edge[:, 0, 0]-head[0], edge[:, 0, 2]-head[2])); edge = edge[order]
    # No line where the hair begins: fine strands start ever more sparsely up to `far` before it, the full ones a little behind, and the whole edge wanders. Each lies on the skin, which bends away under it, and runs from the hair to the edge: a strand narrows and frays where it ends.
    around = np.arange(len(edge))/len(edge)*2*np.pi; sway = .0014*np.sin(7*around+1)+.0011*np.sin(17*around+2)+.0008*np.sin(31*around); gone = np.r_[0, np.cumsum(np.linalg.norm(np.roll(edge[:, 0], -1, 0)-edge[:, 0], axis=1))]      # evenly along the edge, not by guide: those crowd at the ears
    for apart, half, far, thin, up, share in ((.0014, .0042, .0005, 1.0, .0020, 1), (.0020, .0015, .0065, 1.2, .0016, .75), (.0012, .0007, .0110, 1.3, .0022, .5)):
        for at in np.arange(0, gone[-1], apart)+rng.uniform(0, apart, int(np.ceil(gone[-1]/apart))):
            at %= gone[-1]; i = min(len(edge)-1, np.searchsorted(gone, at, 'right')-1); j = (i+1) % len(edge); w = (at-gone[i])/(gone[i+1]-gone[i]+1e-9)
            p = edge[i]*(1-w)+edge[j]*w; back = unit(p[0]-p[1]); o0 = unit(p[0]-head); s = max(0, far*rng.random()**thin+sway[i]*(1-w)+sway[j]*w); long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            x = -s+(long[-1]*share*rng.uniform(.8, 1)+s)*f; q = np.stack([np.interp(x, long, p[:, k]) for k in range(3)], -1); b = np.maximum(0, -x)[:, None]; q += back*b-o0*b*b/.17
            side = np.cross(o0, back); q += side*(rng.normal(0, .0022)*np.sin(np.pi*f)+rng.normal(0, .0012)*(1-f)**2)[:, None]; o = unit(q-head)
            cards.append(((q+o*(.0006+up*np.sin(np.pi*np.clip(f*.95+.02, 0, 1))**.8*rng.uniform(.5, 1.2))[:, None])[::-1], o[::-1], half*rng.uniform(.6, 1.25), 3, 1, rng.normal(0, .12)))
    for count, half in ((230, .0085), (330, .0060), (160, .0030)):
        for p in mixed(tail, T['triangles'], count, lambda q: np.ones(len(q))):
            reach = 1-.30*rng.random()**2.2; x = f*reach*(n-1); i = np.minimum(x.astype(int), n-2); q = p[i]*(1-(x-i))[:, None]+p[i+1]*(x-i)[:, None]; m = line[i]*(1-(x-i))[:, None]+line[i+1]*(x-i)[:, None]
            cards.append((q, unit(q-m+unit(q-head)*.004), half*rng.uniform(.8, 1.2), 1, reach, rng.normal(0, .5)))
    for p in loose:
        # Two hairs to a guide, each on its own way, with half of the guide's bow: three broad ones on one line looked like wire.
        for _ in range(2): q = p[0]+(p[-1]-p[0])*f[:, None]; q = (p+q)/2+rng.uniform(-.006, .006, 3)*f[:, None]; cards.append((q, unit(q-head), .0013*rng.uniform(.22, .38), 2, rng.uniform(.8, 1), rng.normal(0, .4)))
    whole = lambda x: (np.array(x)*1e5).round().astype(int).reshape(-1).tolist(); text = json.dumps({**{k: base[k] for k in ('middle', 'side', 'sheet', 'mean')}, 'coat': {**base['coat'], 'fade': [0 if i < 7*base['coat']['around'] else v for i, v in enumerate(base['coat']['fade'])]}, 'ends': .6, 'rows': n, 'points': whole([c[0] for c in cards]), 'faces': (np.array([c[1] for c in cards])*1e3).round().astype(int).reshape(-1).tolist(), 'half': [round(c[2]*1e5) for c in cards],
        'kind': [c[3] for c in cards], 'reach': [round(float(c[4]), 3) for c in cards], 'column': rng.integers(0, 8, len(cards)).tolist(), 'twist': [round(c[5], 2) for c in cards], 'rooted': 1}, separators=(',', ':'))
    (ROOT/'out/shared/ponytail.json').write_text(text); print('ponytail cards', len(cards), f'{len(text)/1e6:.2f} MB')

def sheets():
    # eight clumps of fine strands each. red brightness, green depth in the clump, blue a number per strand, alpha cover
    rng = np.random.default_rng(5); W, H, up = 1024, 1024, 2; cw = W//8; v = np.linspace(0, 1, H); X = np.arange(cw*up)
    for name in ('strands', 'coils'):
        S = np.zeros((H, W, 4), np.float32)
        for c in range(8):
            lay = np.zeros((H, cw*up, 4), np.float32)
            for z in np.sort(rng.random(120-6*c if name == 'strands' else 64)):
                home = np.clip(rng.normal(0, .23), -.44, .44); id_ = rng.random(); bright = np.clip(.5+.32*z+rng.normal(0, .12), .1, 1)
                if name == 'strands':
                    x0 = cw*up*(.5+home*(1-.16*v)+.018*np.sin(2*np.pi*(v*rng.uniform(.6, 1.7)+rng.random()))+.006*np.sin(2*np.pi*(v*rng.uniform(3, 6)+rng.random()))); wide = rng.uniform(.75, 1.35)*up*(1-.5*np.clip((v-rng.uniform(.6, 1))/.3, 0, 1)); glow = 1
                else:                                                                                   # a corkscrew: the near side of each turn is light, the far side dark
                    turns, start = rng.uniform(4, 7.5), rng.random(); ph = 2*np.pi*(v*turns+start+.10*np.sin(2*np.pi*(v*rng.uniform(.5, 1.5)+rng.random()))); size = rng.uniform(.05, .10); home *= .88
                    x0 = cw*up*(.5+home+.05*np.sin(2*np.pi*(v*rng.uniform(.4, 1.2)+rng.random()))+size*np.sin(ph)); wide = np.full(H, rng.uniform(1.1, 1.9)*up); glow = (.62+.5*np.cos(ph))[:, None]
                cover = np.clip(wide[:, None]-np.abs(X[None]-x0[:, None])+.5, 0, 1); shade = np.clip(bright*glow, .05, 1)*(1-.35*(np.abs(X[None]-x0[:, None])/np.maximum(wide[:, None], .3)).clip(0, 1)**2)
                for k, val in enumerate((shade, .25+.75*z, id_)): lay[..., k] = lay[..., k]*(1-cover)+val*cover
                lay[..., 3] = np.maximum(lay[..., 3], cover)
            g = cv2.GaussianBlur(lay[..., 3], (0, 0), 5)+1e-4; fill = np.dstack([cv2.GaussianBlur(lay[..., k]*lay[..., 3], (0, 0), 5)/g for k in range(3)]); m = lay[..., 3:]; lay[..., :3] = lay[..., :3]*m+fill*(1-m)      # colour runs on under the clear parts: mipmaps do not darken
            S[:, c*cw:(c+1)*cw] = cv2.resize(lay, (cw, H), interpolation=cv2.INTER_AREA)
        (ROOT/'out/shared').mkdir(parents=True, exist_ok=True); cv2.imwrite(str(ROOT/f'out/shared/{name}.png'), (S[..., [2, 1, 0, 3]].clip(0, 1)*255).round().astype(np.uint8))
if __name__ == '__main__':
    if sys.argv[1] == 'cut': [cut(n) for n in sys.argv[2:] or CUTS]
    elif sys.argv[1] == 'ponytail': ponytail(sys.argv[2])
    elif sys.argv[1] == 'sheets': sheets()
    else:
        for w in sys.argv[2:]: (ROOT/f'out/{w}/skull.json').write_text(json.dumps({'az': AZ, 'el': EL, 'mm10': (skull(w)*1e4).round().astype(int).reshape(-1).tolist()}, separators=(',', ':')))

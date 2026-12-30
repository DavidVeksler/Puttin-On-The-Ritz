"""Pictures of a person -> their face map. One rule for everybody: there is no per-person setting in this file, and none may be added.
  python tools/face_map.py <person>
1 light   which mix of lights explains each picture on the plain fitted head (non-negative least squares)
2 skin    each pixel = light x skin + shine, with the shine the solved light predicts. Colour is never muted.
3 merge   broad colour averaged over the views that see a point, fine detail from the one that sees it best
Writes out/<person>/face-color.png (alpha: how much of the face map to show), face-detail.png (slope x, slope y, roughness), light.json (the light of the front picture)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.optimize import nnls
from scipy.spatial import Delaunay
ROOT = Path(__file__).resolve().parents[1]; VIEWS = ('front', 'three_quarter_left', 'three_quarter_right'); SIZE = 1024
BOX = json.loads((ROOT/'tools/face_box.json').read_text())              # the face's rectangle in the body atlas: u0, u1, v0, v1 as in the model
LUM = np.array([.2126, .7152, .0722])
lin = lambda c: np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4).astype(np.float32)
srgb = lambda c: np.where(c <= .0031308, c*12.92, 1.055*np.clip(c, 1e-9, None)**(1/2.4)-.055)
blur = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)
def within(a, w, s):
    w = w.astype(np.float32); g = np.maximum(blur(w, s), 1e-3); return blur(np.nan_to_num(a)*(w[..., None] if a.ndim == 3 else w), s)/(g[..., None] if a.ndim == 3 else g)

def read(who):
    src = ROOT/'inputs/people'/who; return src, json.loads((src/'cameras.json').read_text()), np.load(src/'fit.npz', allow_pickle=False)

def view_of(who, view):
    """The picture, its masks and its light set at the light set's size."""
    src, _, _ = read(who); z = np.load(ROOT/f'out/{who}/{view}-lights.npz'); n = z['set'].shape[1]
    L = z['set'].astype(np.float32); pos = z['position']; hit = np.abs(pos).sum(-1) > 0
    full = lin(cv2.imread(str(src/f'{view}.png'))[..., ::-1]/255.)
    S = L[..., 1]; D = np.stack([np.maximum(L[..., 0]-S, 0)/.6, np.zeros_like(S), np.maximum(L[..., 2]-S, 0)/.3], -1); D[..., 1] = .2*D[..., 0]+.8*D[..., 2]
    k = np.maximum(blur(hit, 1.1), 1e-3)
    for i in range(len(D)): D[i] = blur(D[i]*hit[..., None], 1.1)/k[..., None]; S[i] = blur(S[i]*hit, 1.1)/k
    M = {m.name[len(view)+1:-4]: cv2.resize(cv2.imread(str(m), 0), (n, n), interpolation=cv2.INTER_AREA)/255. for m in (src/'masks').glob(view+'-*.png')}
    return full, cv2.resize(full, (n, n), interpolation=cv2.INTER_AREA), D, S, z['dirs'], pos, hit, M

def solve_light(photo, D, S, use, tone):
    ys, xs = np.nonzero(use); p = np.random.default_rng(1).permutation(len(ys))[:3500]; ys, xs = ys[p], xs[p]
    y, d, s, n = photo[ys, xs], D[:, ys, xs], S[:, ys, xs]*1.6, len(D); a = tone/tone.max()*.6; q = np.ones(y.size)
    for _ in range(8):
        A = ((d*a+s[..., None])/a).transpose(1, 2, 0).reshape(-1, n)*q[:, None]; b = (y/a).ravel()*q
        C = np.linalg.cholesky(A.T@A+(.05**2*(A**2).sum(0).mean())*np.eye(n)); w = nnls(C.T, np.linalg.solve(C, A.T@b), maxiter=4000)[0]
        light, sh = np.tensordot(w, d, 1), w@s; a = np.median((y-sh[:, None])/np.maximum(light, 1e-3), 0); a *= .6/a.max()
        q = np.sqrt(1/(1+((y/(light*a+sh[:, None])-1)/.08)**2)).ravel()
    return w, a, float(np.median(np.abs(y/(light*a+sh[:, None])-1)))

def smooth_light(light, hit):
    """The light set is drawn with few samples. Light on a face varies smoothly and its colour more so; what is finer is noise, and would be painted into the skin."""
    s = len(light)/512; y = np.maximum(light@LUM, 1e-4); tint = within(light/y[..., None], hit & (y > .03), 9*s); return within(y, hit, 1.6*s)[..., None]*np.where(tint > 0, tint, 1)

def without_shine(photo, guess):
    """Take away the shine the solved light predicts. It is broad on skin, and never more than most of the darkest channel, so nothing turns black or grey."""
    s = blur(np.maximum(guess, 0), photo.shape[0]*.0015); most = .6*np.maximum(blur(photo.min(-1), photo.shape[0]*.0015), 1e-4); s = most*np.tanh(s/most)
    return np.maximum(photo-s[..., None], photo*.25), s

def chart(who):
    """For every texel of the face map: the triangle of the fitted head it lies on. The same for everybody, since all heads share points and layout."""
    f = ROOT/'out/chart.npz'
    if not f.exists():
        fit = read(who)[2]; F, uv = fit['faces'].reshape(-1), fit['tri_uvs'].reshape(-1, 2); u0, u1, v0, v1 = BOX['box']; pad = .02
        i = (uv[:, 0] > u0-pad) & (uv[:, 0] < u1+pad) & (uv[:, 1] > v0-pad) & (uv[:, 1] < v1+pad); q, k = np.unique(np.c_[(uv[i]*1e5).round(), F[i]], axis=0, return_index=True); U, V = uv[i][k], F[i][k]
        gx, gy = np.meshgrid(u0+(np.arange(SIZE)+.5)/SIZE*(u1-u0), v1-(np.arange(SIZE)+.5)/SIZE*(v1-v0)); T = Delaunay(U); g = np.c_[gx.ravel(), gy.ravel()]; s = T.find_simplex(g)
        X = T.transform[s]; b = np.einsum('ijk,ik->ij', X[:, :2], g-X[:, 2]); np.savez(f, tri=V[T.simplices[s]].astype(np.int32), bary=np.c_[b, 1-b.sum(1)].astype(np.float32), ok=s >= 0)
    z = np.load(f); return z['tri'], z['bary'], z['ok']
def onto(values, C): tri, bary, _ = C; return np.einsum('ijk,ij->ik', values[tri], bary).reshape(SIZE, SIZE, -1).astype(np.float32)

def main(who, shared=None):
    name = '-shared' if shared else ''
    src, cams, fit = read(who); C = chart(who); V, F = fit['verts'].astype(np.float64), fit['faces']
    fn = np.cross(V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]]); vn = np.zeros_like(V); [np.add.at(vn, F[:, k], fn) for k in range(3)]; vn /= np.linalg.norm(vn, axis=1, keepdims=True)+1e-12
    pos, nrm = onto(V, C), onto(vn, C); mm = np.median(np.linalg.norm(np.diff(pos, axis=0), axis=-1))*1000
    seen, report = [], {}
    for v in VIEWS:
        full, photo, D, S, dirs, place, hit, M = view_of(who, v); n = len(photo); grow = lambda m, r: cv2.dilate((m > .5).astype(np.uint8), np.ones((r, r))) > 0
        plain = (cv2.erode((M['face'] > .5).astype(np.uint8), np.ones((7, 7))) > 0) & hit & ~grow(np.maximum.reduce([M[k] for k in ('brows', 'eyes', 'lips', 'hair', 'scalp_hair')]), 9)
        w, a, miss = solve_light(photo, D, S, plain, np.median(photo[plain], 0)); big = lambda x: cv2.resize(x.astype(np.float32), full.shape[:2], interpolation=cv2.INTER_CUBIC)
        light = smooth_light(np.tensordot(w, D, 1), hit); light = big(light); light = np.maximum(light, .08*np.median(light[big(plain) > .5])); guess = big(np.tensordot(w, S, 1))
        matt, shine = without_shine(full, guess); skin = matt/light
        keep = (np.maximum.reduce([M['face'], M['lips'], M['brows']]) > .5) & hit & ~grow(np.maximum(M['hair'], M['scalp_hair']), 9) & ~grow(M['eyes'], 3)
        keep = blur(cv2.erode(keep.astype(np.uint8), np.ones((5, 5))), 1.5)*keep
        R, t, K = (np.array(cams[v][k]) for k in 'RtK'); q = (pos@R.T+t)@K.T; px = (q[..., :2]/q[..., 2:]).astype(np.float32)
        get = lambda x: np.nan_to_num(cv2.remap(x.astype(np.float32), px[..., 0]*x.shape[1]/cams[v]['width'], px[..., 1]*x.shape[0]/cams[v]['height'], cv2.INTER_CUBIC if x.shape[0] > 1000 else cv2.INTER_LINEAR))
        see = np.linalg.norm(get(place)-pos, axis=-1) < .004; eye = -R.T@t-pos; eye /= np.linalg.norm(eye, axis=-1, keepdims=True)
        wt = np.clip(get(keep), 0, 1)*see*np.clip(((nrm*eye).sum(-1)-.25)/.6, 0, 1); seen.append((get(skin), get(shine/np.maximum(light@LUM, .02)), wt)); report[v] = {'light misfit': round(miss, 3), 'lights': int((w > 1e-3).sum())}
        if v == 'front':
            brow = get(M['brows']); front = {'dirs': dirs.round(4).tolist(), 'weights': w.round(5).tolist(), 'albedo': a.round(4).tolist()}
    front['median'] = None
    # one brightness and one white for all views, from where two of them see the same skin
    ref = seen[0]; out = [ref]
    for s in seen[1:]:
        b = (s[2] > .25) & (ref[2] > .25); out.append((s[0]*np.median(ref[0][b]/np.maximum(s[0][b], 1e-3), 0), s[1], s[2]))
    tot = sum(s[2] for s in out); some = tot > .05; W = sum(s[2] for s in out)+1e-6
    log = [np.log(np.clip(s[0], .003, 4)) for s in out]; wide = 4/mm
    broad = sum(within(l, s[2], wide)*blur(s[2], wide)[..., None] for l, s in zip(log, out))/np.maximum(sum(blur(s[2], wide) for s in out), 1e-3)[..., None]
    best = [s[2]**4 for s in out]; fine = sum((l-within(l, s[2], wide))*b[..., None] for l, s, b in zip(log, out, best))/(sum(best)+1e-9)[..., None]
    skin = np.exp(broad+fine); shine = sum(s[1]*s[2] for s in out)/W
    # onto today's body map: the same middle tone, so that the two meet without a step
    u0, u1, v0, v1 = BOX['box']; gx, gy = np.meshgrid(u0+(np.arange(SIZE)+.5)/SIZE*(u1-u0), v1-(np.arange(SIZE)+.5)/SIZE*(v1-v0))
    old = lin(cv2.imread(str(ROOT/f'out/{who}/body.png'))[..., 2::-1]/255.); (h_, w_) = old.shape[:2]         # the atlas the figure wears; its head tile is that of src/skin.ts
    old = cv2.remap(old, ((2+(gx-.636)/.364)/3*w_-.5).astype(np.float32), ((.825-gy)/.68*h_-.5).astype(np.float32), cv2.INTER_LINEAR)
    solid = tot > .5
    if shared:                                               # another person's body skin, only tinted to this one's tone
        other = lin(cv2.imread(str(ROOT/f'out/{shared}/body.png'))[..., 2::-1]/255.); other = cv2.remap(other, ((2+(gx-.636)/.364)/3*w_-.5).astype(np.float32), ((.825-gy)/.68*h_-.5).astype(np.float32), cv2.INTER_LINEAR)
        tint = np.median(old[solid], 0)/np.median(other[solid], 0); old = other*tint; (ROOT/f'out/{who}/tint.json').write_text(json.dumps({'body': shared, 'tint': tint.round(4).tolist()}))
    skin *= np.median(old[solid], 0)/np.median(skin[solid], 0)
    show = np.clip(tot/.35, 0, 1); flat = cv2.morphologyEx((show > .5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9))); rim = max(cv2.findContours(flat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    solid_ = cv2.copyMakeBorder(cv2.drawContours(np.zeros_like(flat), [rim], -1, 1, cv2.FILLED), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0); inside = cv2.distanceTransform(solid_, cv2.DIST_L2, 5)[1:-1, 1:-1]*mm
    hole = np.clip(blur(show, 1.2)*2-1, 0, 1)[..., None]; colour = np.exp(np.log(np.maximum(skin, 1e-3))*hole+np.log(np.maximum(old, 1e-3))*(1-hole))
    near = within(colour, show > .5, 1.2/mm); near = np.where(blur(show > .5, 1.2/mm)[..., None] > .02, near, within(colour, show > .5, 6/mm)); gap = (cv2.GaussianBlur(1-show, (0, 0), 1.2)*(inside > 6))[..., None]
    colour = colour*(1-gap)+near*np.array([.86, .72, .69], np.float32)*gap
    alpha = np.clip(inside/9, 0, 1); alpha = alpha*alpha*(3-2*alpha)
    # towards the rim the pictures see the skin at a slant and their light is least known: there the broad colour (over 8 mm) goes over to the body's; fine colour stays
    lo_new, lo_old = (within(np.log(np.maximum(x, 1e-3)), np.ones(x.shape[:2]), 8/mm) for x in (colour, old)); rim_ = np.clip((52-inside)/36, 0, 1)[..., None]; rim_ = rim_*rim_*(3-2*rim_)
    colour = colour*np.exp((lo_old-lo_new)*rim_)
    # what is as broad as a cheek is mostly light the solve has missed, not skin: less than half of it is kept; lips, lids, nose and spots are finer and stay whole
    y_new, y_old = (within(np.log(np.maximum(x, 1e-3)), solid & (np.abs(np.log(np.maximum(x@LUM, 1e-3))-np.log(np.median(x[solid]@LUM))) < .5), 13/mm) for x in (colour, old)); colour = colour*np.exp(np.clip(y_old-y_new, -.5, .5)*.6)
    # relief: what is darker than its surroundings over a millimetre or two lies deeper; brows and lashes are hair, not relief
    y = np.log(np.maximum(colour@LUM, 1e-3)); h = blur(y, .35/mm)-blur(y, 1.6/mm); h = np.clip(h, -.18, .12); gyy, gxx = np.gradient(blur(h, .5)); k = 1.3
    rough = np.clip(.52-.14*np.clip(blur(shine, 2.5/mm)/max(np.percentile(shine[solid], 90), 1e-3), 0, 1.2), .36, .6)
    save = lambda f, x: cv2.imwrite(str(ROOT/f'out/{who}/{f}.png'), (np.clip(x, 0, 1)*255).round().astype(np.uint8))
    save('face-color'+name, np.dstack([srgb(colour)[..., ::-1], alpha])); save('face-detail'+name, np.dstack([rough, .5-gyy*k*.5, .5-gxx*k*.5]))
    hair = (brow > .8) & solid; y = colour@LUM; lo_, hi_ = np.percentile(y[hair], (8, 35)); tint = np.median(colour[hair & (y > lo_) & (y < hi_)], 0)
    (ROOT/f'out/{who}/look.json').write_text(json.dumps({'brow': (tint*.8).round(4).tolist()}))
    save('shine', shine*4); tone = np.median(colour[solid], 0); front['colour'] = (np.array(front.pop('albedo'))/tone).round(4).tolist(); front.pop('median'); (ROOT/f'out/{who}/light.json').write_text(json.dumps(front))
    np.savez_compressed(ROOT/f'out/{who}/face-work.npz', weight=tot.astype(np.float16), mm=mm)
    print(who, 'texel %.2f mm' % mm, 'seen %.0f%%' % (some.mean()*100), report)
def own(who):
    """No `shared`: the person keeps their whole body skin, so the two files are the same for the exporter."""
    import shutil; main(who)
    for f in ('color', 'detail'): shutil.copyfile(ROOT/f'out/{who}/face-{f}.png', ROOT/f'out/{who}/face-{f}-shared.png')
    (ROOT/f'out/{who}/tint.json').write_text(json.dumps({'body': who, 'tint': [1, 1, 1]}))
if __name__ == '__main__': own(sys.argv[1]) if sys.argv[2:] == ['own'] else main(*sys.argv[1:3])

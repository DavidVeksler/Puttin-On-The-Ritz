"""Pointed flats for an outfit of the wardrobe, modelled on the foot of the mannequin all outfits are cut on.
  python tools/flats.py <outfit.npz> <body.npz with tri> <out.npz>
Replaces shoes_co and shoes_tri, and the foot's part of `covers`: skin is hidden only where the shoe lies over it with some millimetres to spare."""
import os, subprocess, sys, tempfile
import cv2, numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull, cKDTree
from skimage.measure import marching_cubes

CELL = .001; GAP = .0030                       # metres: grid, leather over skin
FLOOR, THICK = -.0052, .0042                   # the floor, and the sole; the mannequin's ball stands at 0.0016, its heel 8 mm higher, so there is room for a small heel
HEEL = .255                                    # share of the length the heel takes
TIP = .017                                     # the toe reaches this far past the foot
BALL, THROAT = .69, .715                       # shares of the foot's length: where the toe begins to narrow, where the opening ends
TOP = [(-.1, .056), (.02, .056), (.12, .050), (.28, .036), (.42, .0285), (.56, .0255), (.64, .028), (.69, .033), (THROAT, .040), (.76, .070), (1.3, .2)]      # height of the opening's edge over the length
smooth = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))

def frame(foot):
    q = foot[foot[:, 2] < .03][:, :2]; way = np.linalg.eigh(np.cov((q-q.mean(0)).T))[1][:, 1]; way = way if way[1] < 0 else -way; side = np.array([-way[1], way[0]]); u, v = q@way, q@side
    return way, side, u.min(), np.ptp(u), (v.max()+v.min())/2

def shoe(foot):
    way, side, start, L, centre = frame(foot); P = np.c_[foot[:, :2]@way-start, foot[:, :2]@side-centre, foot[:, 2]]
    lo = np.array([-.015, -.060, FLOOR-.006]); size = np.array([L+TIP+.030, .120, .090]); n = (size/CELL).astype(int); U, V, Z = (lo[i]+CELL*np.arange(n[i]) for i in range(3))
    def fill(poly, grow=0):
        img = np.zeros((n[0], n[1]), np.uint8)
        if len(poly) > 2: cv2.fillPoly(img, [np.round((poly[ConvexHull(poly).vertices][:, ::-1]-lo[:2][::-1])/CELL*16).astype(np.int32)], 1, shift=4)
        k = int(round(grow/CELL)); return cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))) if k else img
    # The outline seen from above: the foot's own to the ball, then an almond that leans to the big toe.
    flat = P[P[:, 2] < .040]; edge = [(flat[np.abs(flat[:, 0]-u) < .004][:, 1]) for u in U]; inner = np.array([e.min() if len(e) else np.nan for e in edge]); outer = np.array([e.max() if len(e) else np.nan for e in edge]); b = BALL*L; at = np.argmin(np.abs(U-b)); a0, a1 = inner[at]-GAP, outer[at]+GAP
    big = P[P[:, 0] > .97*L][:, 1].mean(); end = L+TIP; t = np.clip((U-b)/(end-b), 0, 1); mid = (a0+a1)/2+(big*.75-(a0+a1)/2)*t**1.35; half = (a1-a0)/2*np.maximum(0, 1-t**1.75)**.72
    plan = fill(flat[:, :2], GAP); front = (U >= b)[:, None]; almond = (np.abs(V[None]-mid[:, None]) <= half[:, None]) & (U <= end)[:, None]; plan = np.where(front, almond, plan > 0)
    roof = np.interp(U, [b-.03, b, L*.9, end], [.0, .036, .0245, .0115])
    foot_ = np.array([P[np.abs(P[:, 0]-np.clip(u, .012, .985*L)) < .012][:, 2].min() for u in U]); foot_ = gaussian_filter(foot_, 8, mode='nearest'); foot_ = np.where(U > b, np.minimum(foot_, .0045), foot_)      # the underside of the foot
    last = np.zeros(n, bool); sole = np.zeros(n, bool)
    for k, z in enumerate(Z):
        near = P[np.abs(P[:, 2]-z) < .003]; body = fill(near[:, :2], GAP) > 0 if len(near) > 2 else np.zeros_like(plan); dome = z < (roof[:, None]*np.sqrt(np.maximum(0, 1-(.62*(V[None]-mid[:, None])/np.maximum(half[:, None], 1e-4))**2)))
        last[:, :, k] = (body | (dome & (U > b-.03)[:, None])) & plan & (z < roof[:, None]+(U < b)[:, None]*.1)
        wider = cv2.dilate(plan.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; block = cv2.erode(plan.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        sole[:, :, k] = (wider & ((z >= np.maximum(FLOOR, foot_-THICK)) & (z <= foot_+.0008))[:, None]) | (block & ((z >= FLOOR) & (z <= foot_) & (U < HEEL*L+(z-FLOOR)*.5))[:, None])
    surf = lambda vol, s, step: (lambda m: (m[0]*CELL*step+lo, m[1][:, ::-1]))(marching_cubes(gaussian_filter(vol.astype(np.float32), s)[::step[0], ::step[1], ::step[2]], .5))
    # The last goes straight down from a little over the foot's underside: a heel is round, the shoe's is not.
    for i, z in enumerate(foot_): k = np.argmin(np.abs(Z-z-(.011 if U[i] < .35*L else .006))); last[i, :, :k] = last[i, :, k][:, None]
    welt = lambda u: np.interp(u, U, foot_)
    co, tri = surf(last, (2.6, 2.6, 2.0), (3, 3, 3)); co = faired(co, tri, 90); top = np.interp(co[:, 0]/L, *np.array(TOP).T); co, tri = cut(co, tri, co[:, 2]-top); co, tri = cut(co, tri, welt(co[:, 0])-co[:, 2]); under, faces = surf(sole, 1.3, (3, 3, 1))
    co, tri = lighter(co, tri, 2300); under, faces = lighter(under, faces, 1100); co, tri = rim(co, tri, L, welt)
    whole = np.r_[co, under]; tri = np.r_[tri, faces+len(co)]; print('upper', len(tri)-len(faces), 'sole', len(faces)); xy = (whole[:, :1]+start)*way+(whole[:, 1:2]+centre)*side
    return np.c_[xy, whole[:, 2]], tri, P, L

def faired(co, tri, rounds):
    """Takes the terraces of the grid out of a closed surface, forward and back so that it does not shrink."""
    e = np.unique(np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], 1), axis=0); count = np.maximum(np.bincount(e.ravel(), minlength=len(co)), 1)[:, None]
    for much in (.5, -.515)*rounds:
        near = np.zeros_like(co); np.add.at(near, e[:, 0], co[e[:, 1]]); np.add.at(near, e[:, 1], co[e[:, 0]]); co = co+much*(near/count-co)
    return co

def cut(co, tri, f):
    """What lies where f is below 0; triangles across the line are cut on it."""
    new, made, out = list(co), {}, []
    def on(a, b):
        key = (min(a, b), max(a, b))
        if key not in made: t = f[a]/(f[a]-f[b]); made[key] = len(new); new.append(co[a]+(co[b]-co[a])*t)
        return made[key]
    for t in tri:
        inside = [f[i] < 0 for i in t]
        if all(inside): out.append(t)
        elif any(inside):
            k = next(i for i in range(3) if inside[i] != inside[(i+1) % 3] and inside[i] != inside[(i+2) % 3]); a, b, c = t[k], t[(k+1) % 3], t[(k+2) % 3]; p, q = on(a, b), on(a, c)
            out += [[a, p, q]] if inside[k] else [[p, b, c], [p, c, q]]
    return tidy(np.array(new), np.array(out))

def tidy(co, tri):
    key = np.round(co/2e-5).astype(np.int64); _, first, to = np.unique(key, axis=0, return_index=True, return_inverse=True); co, tri = co[first], to.reshape(-1)[tri]; tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]; used, tri = np.unique(tri, return_inverse=True); return co[used], tri.reshape(-1, 3)

def lighter(co, tri, count):
    """Fewer triangles, by Blender's own collapse (set BLENDER to its program)."""
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, 'm.npz'); np.savez(f, co=co, tri=tri)
        code = f"import bpy, numpy as np; z = np.load({f!r}); m = bpy.data.meshes.new('m'); m.from_pydata(z['co'].tolist(), [], z['tri'].tolist()); o = bpy.data.objects.new('o', m); bpy.context.collection.objects.link(o); d = o.modifiers.new('d', 'DECIMATE'); d.ratio = {count/len(tri)}; d.use_collapse_triangulate = True; e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); np.savez({f!r}, co=np.array([v.co[:] for v in e.vertices]), tri=np.array([p.vertices[:] for p in e.polygons]))"
        subprocess.run([os.environ.get('BLENDER', 'blender'), '-b', '--factory-startup', '--python-exit-code', '1', '--python-expr', code], check=True, stdout=subprocess.DEVNULL)
        with np.load(f) as z: return z['co'].astype(float), z['tri'].astype(int)

def normals(co, tri):
    n = np.zeros_like(co); f = np.cross(co[tri[:, 1]]-co[tri[:, 0]], co[tri[:, 2]]-co[tri[:, 0]])
    for k in range(3): np.add.at(n, tri[:, k], f)
    return n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

def rim(co, tri, L, welt):
    """A bound edge round the opening: a fine bead, then the lining for half a centimetre down inside."""
    n = normals(co, tri); sides = {}
    for t in tri:
        for k in range(3): sides[(t[k], t[(k+1) % 3])] = 1
    top = np.interp(co[:, 0]/L, *np.array(TOP).T); open_ = [(a, b) for a, b in sides if (b, a) not in sides and min(co[a, 2]-welt(co[a, 0]), co[b, 2]-welt(co[b, 0])) > .004]; ids = sorted({i for e in open_ for i in e}); after = {a: b for a, b in open_}; before = {b: a for a, b in open_}; p = co[ids].copy(); place = {i: k for k, i in enumerate(ids)}
    for _ in range(6): p = np.array([(co[before[i]]+co[after[i]]+2*co[i])/4 if i in before and i in after else co[i] for i in ids]); co[ids] = p
    m = n[ids]; down = np.array([0, 0, -1.])-m*(m@[0, 0, -1.])[:, None]; down /= np.maximum(np.linalg.norm(down, axis=1, keepdims=True), 1e-6)
    rings = [p+m*.0007-down*.0004, p-down*.0011, p-m*.0012-down*.0004, p-m*.0018+down*.002, p-m*.0021+down*.005]; base = [np.array(ids)]; new = co
    for r in rings: base.append(np.arange(len(r))+len(new)); new = np.r_[new, r]
    more = [q for a, b in open_ for r, s in zip(base, base[1:]) for q in ([r[place[b]], r[place[a]], s[place[a]]], [r[place[b]], s[place[a]], s[place[b]]])]
    return new, np.r_[tri, np.array(more)]

if __name__ == '__main__':
    outfit, body, to = sys.argv[1:4]; z = dict(np.load(outfit)); B = z['body'].astype(float); hidden = z['covers'].copy(); pairs = []
    for s in (1, -1):
        mine = np.flatnonzero((B[:, 0]*s > 0) & (B[:, 2] < .125)); co, tri, P, L = shoe(B[mine]*[s, 1, 1]); co[:, 0] *= s; pairs.append((co, tri if s > 0 else tri[:, ::-1]))
        u = P[:, 0]/L; hidden[mine] = P[:, 2] < np.interp(u, *np.array(TOP).T)-np.where(P[:, 2] > .02, .0055, .004)
    z['covers'] = hidden; z['shoes_co'] = np.r_[pairs[0][0], pairs[1][0]].astype(z['shoes_co'].dtype); z['shoes_tri'] = np.r_[pairs[0][1], pairs[1][1]+len(pairs[0][0])].astype(z['shoes_tri'].dtype)
    z['shoes_made'] = np.array(True)      # whole already: the build neither mends nor evens them
    np.savez_compressed(to, **z); print('points', len(z['shoes_co']), 'triangles', len(z['shoes_tri']))

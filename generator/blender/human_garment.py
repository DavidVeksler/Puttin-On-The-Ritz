"""Outfits made from pictures: Krea dresses the green mannequin, TRELLIS.2 makes the picture solid, this cuts the clothes off it, and any person wears them.

  blender -b --python blender/human_garment.py -- <outfit> <trellis2.glb> <mannequin.npz>      # writes assets/human-wardrobe/<outfit>.npz
In the picture the top is white, what is worn below blue, the shoes red, what shows inside an open jacket or at a contrast collar yellow, and the mannequin green: that is how the pieces
are told apart. Their real colours are the wearer's.
`worn` lays an outfit on a person: every point follows the skin near it, first from the mannequin's body to the person's, then from the fitting pose to the person's own."""
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from human_lib import bvh_of, coords, edge_array, link, set_coords, vertex_normals

WARDROBE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'human-wardrobe')
SLOTS = ('top', 'bottom', 'shoes', 'inner')          # a piece's place here is its dye and the whole part of its cloth u over 10
KIND = {'top': 0, 'bottom': 1, 'shoes': 2, 'inner': 4}      # what `kinds` calls it; 3 is the mannequin
BUDGET = {'top': 30000, 'bottom': 20000, 'shoes': 8000, 'inner': 10000}
UNDER = 7          # rings the inner piece goes on under what covers it, so that no covered skin shows at the edge between them


def outfits():
    return {f[:-4] for f in os.listdir(WARDROBE) if f.endswith('.npz')} if os.path.isdir(WARDROBE) else set()


def said(name):
    """The outfit's own line in wardrobe.json."""
    with open(os.path.join(WARDROBE, 'wardrobe.json'), encoding='utf-8') as file:
        return json.load(file)['outfits'].get(name, {})


def nearest(points, co, k):
    """Indices and inverse-distance weights of the k points of `points` next to every one of `co`."""
    tree = KDTree(len(points))
    for i, p in enumerate(points):
        tree.insert(p, i)
    tree.balance()
    at, w = np.empty((len(co), k), int), np.empty((len(co), k))
    for i, p in enumerate(co):
        found = tree.find_n(p, k)
        at[i], w[i] = [f[1] for f in found], [1 / (f[2] + 0.004) ** 2 for f in found]
    return at, w / w.sum(1, keepdims=True)


def smoothed(values, edges, steps, amount=0.5):
    count = np.maximum(np.bincount(edges.ravel(), minlength=len(values)), 1)[:, None]
    for _ in range(steps):
        total = np.zeros_like(values)
        np.add.at(total, edges[:, 0], values[edges[:, 1]])
        np.add.at(total, edges[:, 1], values[edges[:, 0]])
        values = values * (1 - amount) + total / count * amount
    return values


def solid(path):
    """Points, triangles and the colour at every point of the model, joined where its texture was cut."""
    bpy.ops.import_scene.gltf(filepath=path)
    co, tri, rgb, base = [], [], [], 0
    for o in [o for o in bpy.data.objects if o.type == 'MESH' and len(o.data.polygons) > 1000]:
        me = o.data
        me.calc_loop_triangles()
        n = len(me.loop_triangles)
        v, l = np.empty(n * 3, int), np.empty(n * 3, int)
        me.loop_triangles.foreach_get('vertices', v)
        me.loop_triangles.foreach_get('loops', l)
        uv = np.empty(len(me.loops) * 2)
        me.uv_layers[0].data.foreach_get('uv', uv)
        uv = uv.reshape(-1, 2)
        image = next(x.image for m in me.materials for x in m.node_tree.nodes if x.type == 'TEX_IMAGE' and any(k.to_socket.name == 'Base Color' for q in x.outputs for k in q.links) or
                     x.type == 'TEX_IMAGE' and x.image and x.image.colorspace_settings.name == 'sRGB')
        w, h = image.size
        px = np.empty(w * h * 4, np.float32)
        image.pixels.foreach_get(px)
        px = px.reshape(h, w, 4)[..., :3]
        c = np.zeros((len(me.vertices), 3))
        c[v] = px[np.clip((uv[l, 1] * h).astype(int), 0, h - 1), np.clip((uv[l, 0] * w).astype(int), 0, w - 1)]
        m = np.array(o.matrix_world)
        co.append(coords(me) @ m[:3, :3].T + m[:3, 3])
        tri.append(v.reshape(-1, 3) + base)
        rgb.append(c)
        base += len(c)
        o.hide_render = True
    co, tri, rgb = np.concatenate(co), np.concatenate(tri), np.concatenate(rgb)
    _u, first, same = np.unique(np.round(co / np.ptp(co[:, 2]) * 40000).astype(int), axis=0, return_index=True, return_inverse=True)
    tri = same.ravel()[tri]
    return co[first], tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])], rgb[first]


def outside(co, tri, sole, skin, rays=48):
    """Which triangles can be seen from outside: TRELLIS builds cloth as two walls, often with the figure's skin as a third, and only the outer one is the garment."""
    from mathutils.bvhtree import BVHTree
    tree = BVHTree.FromPolygons(co.tolist(), tri.tolist())
    a, b, c = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    middle = (a + b + c) / 3 + n * 0.0004
    k = np.arange(rays) + 0.5
    z, turn = 1 - 2 * k / rays, k * 2.39996
    around = np.stack([np.cos(turn) * np.sqrt(1 - z * z), np.sin(turn) * np.sqrt(1 - z * z), z], -1)
    ways = np.concatenate([n[:, None], n[:, None] * 1.15 + around[None]], 1)
    ways[~sole, :, 2] = np.maximum(ways[~sole, :, 2], -0.15 * np.linalg.norm(ways[~sole, :, :2], axis=-1) - 0.02)      # not up a skirt or a trouser leg
    seen = np.zeros(len(tri), bool)

    def wrapped(p, n):
        """The side of a sweater looks at skin too, the arm's; but it lies round the skin behind it, with at most its own lining and the figure's skin between."""
        body = skin.ray_cast(p, -n, 0.3)
        if body[0] is None or body[1].dot(n) < 0:
            return False
        at, sheets = 0.0008, 0
        while sheets < 3:
            hit = tree.ray_cast(p - n * at, -n, body[3] - at) if body[3] > at else (None,)
            if hit[0] is None:
                break
            at, sheets = at + hit[3] + 0.0005, sheets + 1
        return sheets < 3
    for i in range(len(tri)):
        p = Vector(middle[i])
        for d in ways[i]:
            if d @ n[i] > 0.05 and tree.ray_cast(p, Vector(d))[0] is None:
                seen[i] = True
                break
        # Lining: it looks at the skin and has the outer cloth right behind it. The outer sheet is drawn from both sides, so nothing is missed; left in, scraps of it lie black at every cuff.
        if seen[i] and not sole[i]:
            _q, up, _f, near = skin.find_nearest(p)
            if near < 0.12 and up.dot(Vector(n[i])) < -0.2 and not wrapped(p, Vector(n[i])):
                back = tree.ray_cast(p - Vector(n[i]) * 0.0008, -Vector(n[i]), 0.012)
                seen[i] = back[0] is None or back[1].dot(Vector(n[i])) > -0.3
    return seen


def onto_feet(co, shoes, body):
    """Each shoe goes to the mannequin's own foot: turned, lengthened and moved to it. Krea does not draw the feet quite where the body has them."""
    foot = body[body[:, 2] < 0.075]
    for side in (1, -1):
        s, f = shoes & (co[:, 0] * side > 0), foot[foot[:, 0] * side > 0][:, :2]
        if s.sum() < 100:
            continue
        p = co[s][:, :2]

        def frame(q):
            way = np.linalg.eigh(np.cov((q - q.mean(0)).T))[1][:, 1]
            way = way if way[1] < 0 else -way
            along, across = q @ way, q @ [-way[1], way[0]]
            return way, (along.max() + along.min()) / 2, (across.max() + across.min()) / 2, np.ptp(along), np.ptp(across)
        a, b = frame(p), frame(f)
        long, wide = b[3] * 1.07 / a[3], max(1, b[4] * 1.08 / a[4])
        u, v = (p @ a[0] - a[1]) * long + b[1], (p @ [-a[0][1], a[0][0]] - a[2]) * wide + b[2]
        co[s, :2] = u[:, None] * b[0] + v[:, None] * np.array([-b[0][1], b[0][0]])
        # The mannequin stands flat: the sole lies on its floor. Fitted by its height, a model's shoes hang below it, and the toes came out over them.
        y, z = co[s, 1], co[s, 2]
        cut = np.linspace(y.min(), y.max(), 9)
        bins = [(p + q) / 2 for p, q in zip(cut, cut[1:]) if ((y >= p) & (y <= q)).any()]
        low = [np.percentile(z[(y >= p) & (y <= q)], 2) for p, q in zip(cut, cut[1:]) if ((y >= p) & (y <= q)).any()]
        co[s, 2] = z + foot[:, 2].min() - 0.01 - np.interp(y, bins, low)


def covers(body, faces, pieces, skirt, shoes=None):
    """Which points of the body the outfit covers. Worked out once, on the mannequin; every body has the same points, so whoever wears the outfit loses exactly this skin and nothing
    can show through. A point is covered when the way out of the skin meets the cloth's inner side, or when it stands out through cloth that lies just inside it."""
    mesh = bpy.data.meshes.new('body')
    mesh.from_pydata(body.tolist(), [], faces)
    n, edges = vertex_normals(mesh), edge_array(mesh)
    trees = [bvh_of(co, tri) for co, tri in pieces]
    out = np.zeros(len(body))
    for i, (p, d) in enumerate(zip(body, n)):
        a, d = Vector(p), Vector(d)
        for t in trees:
            hit = t.ray_cast(a, d, 0.2)
            back = hit if hit[0] is not None else t.ray_cast(a, -d, 0.06)
            if back[0] is not None and back[1].dot(d) > 0.1:
                out[i] = 1
                break
    if shoes is not None:                               # the wardrobe's shoes are closed: the foot below their rim is inside them
        for side in (1, -1):
            shoe, foot = shoes[0][shoes[0][:, 0] * side > 0], body[:, 0] * side > 0
            out[foot & (body[:, 2] < np.percentile(shoe[:, 2], 99) - 0.004)] = 1
    under = smoothed(out[:, None], edges, 10)[:, 0] > 0.5
    legs = (body[:, 2] < 0.47 * body[:, 2].max()) if skirt else np.zeros(len(body), bool)
    for ring in range(14):                              # skin stays 4 to 5 cm into every opening, and further up a skirt
        open_ = ~under
        grow = open_.copy()
        grow[edges[:, 0]] |= open_[edges[:, 1]]
        grow[edges[:, 1]] |= open_[edges[:, 0]]
        under = ~grow if ring < 8 else np.where(legs, ~grow, under)
    return under


def close_holes(bm, skin):
    """An opening of a garment has a limb or a neck through it, so its middle lies deep in the body. Any other hole is a fault, up to the size of a hem, and so is every one too small
    for a wrist."""
    import bmesh
    rim, small, faults = {e for e in bm.edges if e.is_boundary}, [], 0
    while rim:
        loop, todo = [], [rim.pop()]
        while todo:
            e = todo.pop()
            loop.append(e)
            near = [k for v in e.verts for k in v.link_edges if k in rim]
            rim.difference_update(near)
            todo += near
        round_ = sum(e.calc_length() for e in loop)
        middle = sum(((e.verts[0].co + e.verts[1].co) / 2 * e.calc_length() for e in loop), Vector()) / max(round_, 1e-9)
        q, n, _f, _d = skin.find_nearest(middle)
        stray = (middle - q).dot(n) > -0.020
        if round_ < 0.16 or round_ < 0.42 and stray:
            small += loop
        if round_ > 0.05 and (stray and round_ < 1.0 or round_ < 0.16):
            faults += round_
    made = bmesh.ops.holes_fill(bm, edges=small, sides=0)['faces']
    bmesh.ops.triangulate(bm, faces=made)
    return faults


def brief(name):
    """The outfit's line in wardrobe.json, made already (`outfits`) or planned (`looks`)."""
    file = json.load(open(os.path.join(WARDROBE, 'wardrobe.json'), encoding='utf-8'))
    return {**file.get('looks', {}), **file['outfits']}.get(name, {})


def kinds(rgb, layered=False):
    """0 top (white), 1 bottom (blue), 2 shoes (red), 3 mannequin (green), 4 inner (yellow)."""
    r, g, b = rgb.T
    most, least = rgb.max(1), rgb.min(1)
    grey = (most - least) < 0.22 * np.maximum(most, 0.12)
    out = np.where(g >= np.maximum(r, b), 3, np.where(b >= r, 1, 2))
    yellow = layered & (most > 0.3) & (np.minimum(r, g) - b > 0.4 * most) & (g > 0.72 * r) & (r > 0.72 * g)      # red and green alike: the plastic's green has far less red
    if (out[~grey] == 1).mean() > 0.1:          # with trousers or a skirt: faded denim at a fly or a seam is greyish too, but dim and blue, and taken for white it was cut out
        grey &= (most > 0.55) | (b - r < 0.03)
    return np.where(grey, 0, np.where(yellow, 4, out))


def align(co, body, held):
    """The model on the mannequin: turned the right way round, scaled to its height, then drawn onto it by the points in `held` (green skin)."""
    co = co - [(co[:, 0].max() + co[:, 0].min()) / 2, 0, co[:, 2].min()]
    co *= np.ptp(body[:, 2]) / np.ptp(co[:, 2])
    tree = bvh_of(body, FACES)
    best = None
    for turn in (1, -1):
        p = co * [turn, turn, 1]
        p[:, 1] += np.median(body[:, 1]) - np.median(p[:, 1])
        pick = np.flatnonzero(held)[:: max(1, held.sum() // 4000)]
        for step in range(40):
            hit = np.array([tree.find_nearest(Vector(q))[0] for q in p[pick]])
            far = np.linalg.norm(hit - p[pick], axis=1)
            use = far < np.percentile(far, 80)
            a, b = p[pick][use], hit[use]
            ma, mb = a.mean(0), b.mean(0)
            u, s, vt = np.linalg.svd((b - mb).T @ (a - ma))
            fix = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
            turn_ = u @ fix @ vt
            scale = np.clip((s * np.diag(fix)).sum() / ((a - ma) ** 2).sum(), 0.98, 1.02)
            p = (p - ma) @ turn_.T * scale + mb
        error = float(np.median(far))
        if best is None or error < best[0]:
            best = error, p
    print(f'  laid on the mannequin with {best[0] * 1000:.1f} mm between them')
    return best[1]


def make(name, model, mannequin):
    global FACES
    base = np.load(mannequin)
    start = np.r_[0, np.cumsum(base['size'])]
    FACES = [tuple(int(i) for i in base['faces'][a:b]) for a, b in zip(start, start[1:])]
    body = base['posed']
    co, tri, rgb = solid(model)
    kind = kinds(rgb, 'inner' in brief(name))
    print(f'  {len(tri)} triangles; ' + ', '.join(f'{n} {np.mean(kind == k):.0%}' for k, n in enumerate(('top', 'bottom', 'shoes', 'skin', 'inner'))))
    co = align(co, body, kind == 3)
    edges = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
    # Specks and shadows in the colour: what most of the neighbourhood is. Feet are shoes, whatever the picture made of the soles.
    kind = smoothed(np.eye(5)[kind], edges, 12).argmax(1)
    seen = smoothed(np.bincount(tri.ravel(), np.repeat(outside(co, tri, (kind[tri] == 2).all(1), bvh_of(body, FACES)), 3), len(co))[:, None] / np.maximum(np.bincount(tri.ravel(), minlength=len(co)), 1)[:, None], edges, 4)[:, 0] > 0.5
    print(f'  {seen.mean():.0%} of it is seen from outside')
    onto_feet(co, kind == 2, body)
    pieces, skin, faults = {}, bvh_of(body, FACES), 0
    for key in SLOTS:
        face = ((kind[tri] == KIND[key]).sum(1) >= 2) & (seen[tri].sum(1) >= 2)
        if face.sum() < 400:
            continue
        own, points = face, co
        if key == 'inner':                                  # it goes on under the jacket's edge, a little deeper
            near, core = np.zeros(len(co), bool), np.zeros(len(co), bool)
            core[tri[own]] = True
            near[:] = core
            for _ in range(UNDER):
                grow = near.copy()
                grow[edges[near[edges[:, 0]], 1]] = True
                grow[edges[near[edges[:, 1]], 0]] = True
                near = grow
            face = own | ((kind[tri] == KIND['top']).all(1) & (seen[tri].sum(1) >= 2) & near[tri].all(1))
            normal = np.zeros_like(co)
            flat = np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]])
            for k in range(3):
                np.add.at(normal, tri[:, k], flat)
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
            points = co - np.where(core[:, None], 0, normal * 0.004)
        ids = np.unique(tri[face])
        remap = np.full(len(co), -1)
        remap[ids] = np.arange(len(ids))
        mesh = bpy.data.meshes.new(key)
        mesh.from_pydata(points[ids].tolist(), [], remap[tri[face]].tolist())
        obj = link(bpy.data.objects.new(key, mesh))
        # only the large parts: crumbs of a colour elsewhere are not clothes
        parent = np.arange(len(ids))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a, b in edge_array(mesh):
            parent[root(a)] = root(b)
        part = np.array([root(i) for i in range(len(ids))])
        names, count = np.unique(part, return_counts=True)
        good = np.isin(part, names[count > max(60, count.max() * 0.12)])
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not good[v.index]], context='VERTS')
        for _ in range(3):                                  # where two edges of the cut meet in one point, the cut goes round it
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if sum(e.is_boundary for e in v.link_edges) > 2], context='VERTS')
        for _ in range(4):                                  # teeth: triangles that hang on by one side
            bmesh.ops.delete(bm, geom=[f for f in bm.faces if sum(e.is_boundary for e in f.edges) >= 2], context='FACES')
        if key != 'inner':                                  # its edges lie under the jacket: nothing to close, nothing to count
            faults += close_holes(bm, skin)
        for _ in range(40):                                 # a cut follows the colour's pixels: even it out along itself
            rim = {v: [e.other_vert(v) for e in v.link_edges if e.is_boundary] for v in bm.verts if v.is_boundary}
            new = {v: v.co * 0.5 + (o[0].co + o[1].co) * 0.25 for v, o in rim.items() if len(o) == 2}
            for v, p in new.items():
                v.co = p
        bm.to_mesh(mesh)
        bm.free()
        m = obj.modifiers.new('Reduce', 'DECIMATE')
        m.ratio = min(1, BUDGET[key] / max(1, len(mesh.polygons)))
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.ops.object.modifier_apply(modifier=m.name)
        t = np.array([tuple(p.vertices) for p in obj.data.polygons])
        pieces[key + '_co'], pieces[key + '_tri'] = coords(obj.data).astype(np.float32), t.astype(np.int32)
        print(f'  {key}: {len(t)} triangles')
    os.makedirs(WARDROBE, exist_ok=True)
    cloths = [(pieces[k + '_co'].astype(float), pieces[k + '_tri']) for k in SLOTS if k + '_co' in pieces]
    shoes = (pieces['shoes_co'].astype(float), pieces['shoes_tri']) if 'shoes_co' in pieces else None
    under = covers(body, FACES, cloths, 'bottom_co' not in pieces, shoes)
    print(f'  covers {under.mean():.0%} of the skin; {faults:.2f} m of false edges')
    np.savez_compressed(os.path.join(WARDROBE, f'{name}.npz'), body=body.astype(np.float32), covers=under, **pieces)


def covered(name, body):
    """The skin that goes under this outfit on this person. The neck and 8 cm round it stay, since a hood or a collar stands off it, and so do the
    last 8 cm of the forearm: a cuff slides when the hand turns. An island of skin smaller than a palm that reaches neither head nor hand is under the cloth too:
    left there, it pushes the sleeve over it into a crumple."""
    under, edges = np.load(os.path.join(WARDROBE, f'{name}.npz'))['covers'].copy(), edge_array(body.data)
    named = {g.index: g.name for g in body.vertex_groups}

    def share(*starts):
        return np.array([sum(g.weight for g in v.groups if named[g.group].startswith(starts)) for v in body.data.vertices])
    open_ = share('LeftHand', 'RightHand', 'Neck', 'Head') > 0.5
    co = coords(body.data)
    long_, far = np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1), np.where(open_, 0.0, 1.0)
    for _ in range(60):                                 # along the skin, in metres
        np.minimum.at(far, edges[:, 0], far[edges[:, 1]] + long_)
        np.minimum.at(far, edges[:, 1], far[edges[:, 0]] + long_)
    under &= far > 0.08
    near, seen, closed = [[] for _ in co], under.copy(), 0
    for a, b in edges[~under[edges].any(1)].tolist():
        near[a].append(b)
        near[b].append(a)
    for start in np.flatnonzero(~under):
        if seen[start]:
            continue
        seen[start], island = True, [start]
        for i in island:
            for j in near[i]:
                if not seen[j]:
                    seen[j] = True
                    island.append(j)
        if not open_[island].any() and np.linalg.norm(np.ptp(co[island], axis=0)) < 0.10:
            under[island], closed = True, closed + len(island)
    print(f'  {name}: {closed} points of skin in islands under the cloth')
    return under


# How far a piece of cloth spreads what the skin under it does: rounds for the move to another body, and for the turn into the pose. Under 100 a sleeve crumples through itself on a thin arm.
CARRY = (120, 100)


def rims(bm):
    """The open edges of a mesh as loops of points in order. A loop that meets itself is left out."""
    todo, out = {v for v in bm.verts if v.is_boundary}, []
    while todo:
        first = todo.pop()
        loop, last, here = [first], None, first
        while True:
            ways = [e.other_vert(here) for e in here.link_edges if e.is_boundary]
            if len(ways) != 2:
                loop = []
                break
            step = ways[0] if ways[0] is not last else ways[1]
            if step is first:
                break
            if step not in todo:
                loop = []
                break
            todo.discard(step)
            loop.append(step)
            last, here = here, step
        if len(loop) > 2:
            out.append(loop)
    return out


def untie(bm):
    """Where two open edges touch in one point, the point is split: each opening is then a loop of its own. An edge that three faces share would end a loop half way: its
    smallest face, a sliver of the cut, goes first."""
    import bmesh
    for _ in range(4):
        slivers = {min(e.link_faces, key=lambda f: f.calc_area()) for e in bm.edges if len(e.link_faces) > 2}
        if not slivers:
            break
        bmesh.ops.delete(bm, geom=list(slivers), context='FACES')
    for v in [v for v in bm.verts if sum(e.is_boundary for e in v.link_edges) > 2]:
        fans, todo = [], set(v.link_faces)
        while todo:
            fan, stack = set(), [todo.pop()]
            while stack:
                f = stack.pop()
                fan.add(f)
                near = {g for e in f.edges if v in e.verts for g in e.link_faces if g in todo}
                todo -= near
                stack += near
            fans.append(fan)
        for fan in fans[1:]:
            bmesh.utils.vert_separate(v, [e for e in v.link_edges if e.is_boundary and e.link_faces[0] in fan])
    bm.verts.ensure_lookup_table()


def through(loop, axes, slack=0.035):
    """Whether a limb, the trunk or the neck goes through a loop: its axis meets the loop's plane inside the loop."""
    p = np.array([v.co for v in loop])
    middle = p.mean(0)
    _u, _s, frame = np.linalg.svd(p - middle)
    flat, n = (p - middle) @ frame[:2].T, frame[2]
    for a, b in axes:
        along = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        a, b = a - along * 0.05, b + along * 0.05          # joints lie inside the limb, and a cuff at its very end
        da, db = (a - middle) @ n, (b - middle) @ n
        if da * db > 0 or abs(da - db) < 1e-9:
            continue
        x, y = frame[:2] @ (a + (b - a) * da / (da - db) - middle)
        inside, j = False, len(flat) - 1
        for i in range(len(flat)):
            (x0, y0), (x1, y1) = flat[i], flat[j]
            if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
                inside = not inside
            j = i
        if inside or np.linalg.norm(flat - [x, y], axis=1).min() < slack:
            return True
    return False


def refine(bm, patch, size, old):
    """Makes a patch as fine as the cloth round it and lays it smooth between its edges."""
    import bmesh
    patch = set(patch)
    for _ in range(6):                                  # as fine as the cloth round it
        long_ = [e for e in {e for f in patch if f.is_valid for e in f.edges} if e.calc_length() > 1.7 * size and all(f in patch for f in e.link_faces)]
        if not long_:
            break
        cut = bmesh.ops.subdivide_edges(bm, edges=long_, cuts=1)
        seen = {f for g in cut['geom'] if isinstance(g, (bmesh.types.BMVert, bmesh.types.BMEdge)) for f in g.link_faces}
        patch = {f for f in patch if f.is_valid} | seen
        patch = {f for f in patch if f.is_valid}
        patch = patch | set(bmesh.ops.triangulate(bm, faces=[f for f in patch if len(f.verts) > 3])['faces'])
    for f in patch:
        if f.is_valid:
            f[old] = 0
    inner = [v for v in {v for f in patch if f.is_valid for v in f.verts} if not v.is_boundary and all(f in patch for f in v.link_faces)]
    for _ in range(80):
        to = [sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges) for v in inner]
        for v, q in zip(inner, to):
            v.co = q


def notches(bm, old):
    """A tear that runs out through a hem is part of the hem's loop. Where the way along the loop from one point to another is much longer than the gap between them, the gap is bridged:
    what is above it is then an opening of its own. The front of an open jacket goes up to the neck, much further than any tear."""
    import bmesh
    for _ in range(6):
        best = None
        for loop in rims(bm):
            n = len(loop)
            p = np.array([v.co for v in loop])
            step = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1)
            total = step.sum()
            if total < 0.9:
                continue
            at = np.r_[0, np.cumsum(step)[:-1]]
            for i in np.flatnonzero(p[:, 2] < p[:, 2].min() + 0.07):          # a tear starts at the hem
                along = (at - at[i]) % total
                gap = np.linalg.norm(p - p[i], axis=1)
                good = (along > 0.26) & (along < 0.75) & (gap < 0.2) & (along > 1.6 * gap) & (np.abs(p[:, 2] - p[i, 2]) < 0.06)
                for j in np.flatnonzero(good):
                    inside = p[[(i + k) % n for k in range((j - i) % n)]]
                    if len(inside) > 1 and inside[1:, 2].mean() > p[i, 2] + 0.02 and (best is None or along[j] - 2 * gap[j] > best[0]):
                        best = along[j] - 2 * gap[j], loop[i], loop[j], [loop[(i + k) % n] for k in range(1, (j - i) % n)]
        if best is None or bm.edges.get((best[1], best[2])):
            return
        size = float(np.median([e.calc_length() for e in bm.edges]))
        a, b = best[1], best[2]
        gap = (a.co - b.co).length
        many, chain = max(1, round((a.co - b.co).length / size)), [a]
        chain += [bm.verts.new(a.co.lerp(b.co, k / many)) for k in range(1, many)] + [b]
        refine(bm, bmesh.ops.triangulate(bm, faces=[bm.faces.new([a, *best[3], b, *chain[-2:0:-1]])])['faces'], size, old)
        bm.verts.index_update()
        print(f'  a tear of {best[0]:.2f} m through the hem closed over {gap * 100:.0f} cm')


def even_hem(bm):
    """A skirt's hem comes out of the picture ragged, and more so where a tear was bridged: it is cut to one line, at most 6 cm up. Trouser legs and jackets are left alone."""
    import bmesh
    for loop in rims(bm):
        z = np.array([v.co.z for v in loop])
        if sum((a.co - b.co).length for a, b in zip(loop, loop[1:] + loop[:1])) < 0.9 or z.max() > 0.75:
            continue
        line = min(np.percentile(z, 90) + 0.003, z.min() + 0.06)
        near = np.array([v.co for v in loop])
        middle, reach = near.mean(0), np.linalg.norm(near[:, :2] - near.mean(0)[:2], axis=1).max() + 0.1
        faces = [f for f in bm.faces if (f.calc_center_median() - Vector(middle)).to_2d().length < reach]
        geom = list({v for f in faces for v in f.verts}) + list({e for f in faces for e in f.edges}) + faces
        bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, 0, line), plane_no=(0, 0, 1), clear_inner=True)
        bmesh.ops.dissolve_degenerate(bm, dist=0.0008, edges=[e for e in bm.edges if e.is_boundary])
        # What hung below in points is left as scraps.
        todo = {v for v in bm.verts if v.co.z < line + 0.05}
        while todo:
            part, stack = [], [todo.pop()]
            while stack and len(part) < 400:
                v = stack.pop()
                part.append(v)
                near_ = {e.other_vert(v) for e in v.link_edges} - set(part) - set(stack)
                todo -= near_
                stack += near_
            if not stack and len(part) < 400:
                bmesh.ops.delete(bm, geom=part, context='VERTS')
        print(f'  hem cut to one line, {(line - z.min()) * 100:.1f} cm up')
        return


def even_rims(bm):
    """The edge of a collar, a front or a neckline was cut along the colours of a picture and then thinned out: it is left with teeth. They go, and the edge is evened along itself without
    drawing in (every step forward is followed by one back), the cloth behind it a little."""
    import bmesh
    for _ in range(2):
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if sum(e.is_boundary for e in f.edges) >= 2], context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    for loop in rims(bm):
        if len(loop) < 12:
            continue
        p = start = np.array([v.co for v in loop])
        for _ in range(10):
            for much in (0.5, -0.53):
                p = p + much * ((np.roll(p, 1, 0) + np.roll(p, -1, 0)) / 2 - p)
        for v, q in zip(loop, p):
            v.co = Vector(q)
        moved, done = {v: Vector(d) for v, d in zip(loop, p - start)}, set(loop)
        for share in (0.6, 0.3):
            ring = {}
            for v in moved:
                for e in v.link_edges:
                    o = e.other_vert(v)
                    if o not in done:
                        ring.setdefault(o, []).append(moved[v])
            moved = {v: sum(d, Vector()) / len(d) * share for v, d in ring.items()}
            done |= set(moved)
            for v, d in moved.items():
                v.co += d


def mend(mesh, axes, shoe=False):
    """Closes what the cut left open. The picture never showed the panel behind an arm, the side of a pleat or the seam of a placket, so the model has no cloth there. An opening is one only
    where a limb, the trunk or the neck goes through it; every other loop is filled with a patch as fine as the cloth, relaxed between its edges. Shoes also lose their splinters and
    the teeth of their rim."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(mesh)
    size = float(np.median([e.calc_length() for e in bm.edges]))
    old = bm.faces.layers.int.new('old')
    for f in bm.faces:
        f[old] = 1
    untie(bm)
    if not shoe:
        notches(bm, old)
        untie(bm)
    if shoe:
        for _ in range(4):                                  # a splinter: one point far from all round it
            far = {}
            for v in bm.verts:
                near = [e.other_vert(v).co for e in v.link_edges]
                if near:
                    m = sum(near, Vector()) / len(near)
                    if (v.co - m).length > 1.6 * size:
                        far[v] = m
            for v, m in far.items():
                v.co = m
    closed, length = 0, 0.0
    settled = set()                                         # openings looked at, by where they are: the operators below leave no point of the mesh as it was
    while True:
        loop = next((r for r in rims(bm) if tuple(np.round(np.mean([v.co for v in r], axis=0), 4)) not in settled), None)
        if loop is None:
            break
        settled.add(tuple(np.round(np.mean([v.co for v in loop], axis=0), 4)))
        round_ = sum((a.co - b.co).length for a, b in zip(loop, loop[1:] + loop[:1]))
        if round_ > 1.3 or (shoe and round_ > 0.12) or through(loop, axes):
            continue
        edges = [bm.edges.get((a, b)) for a, b in zip(loop, loop[1:] + loop[:1])]
        made = bmesh.ops.holes_fill(bm, edges=edges, sides=0)['faces']
        if not made:                                        # a loop it will not fill gets a fan about its middle
            middle = bm.verts.new(np.mean([v.co for v in loop], axis=0))
            made = [bm.faces.new((a, b, middle)) for a, b in zip(loop, loop[1:] + loop[:1])]
        closed, length = closed + 1, length + round_
        refine(bm, bmesh.ops.triangulate(bm, faces=made)['faces'], size, old)
    for loop in rims(bm):                                   # crumbs of holes the work above leaves
        if sum((a.co - b.co).length for a, b in zip(loop, loop[1:] + loop[:1])) < 0.13 and not through(loop, axes, 0.0):
            for f in bmesh.ops.triangulate(bm, faces=bmesh.ops.holes_fill(bm, edges=[bm.edges.get((a, b)) for a, b in zip(loop, loop[1:] + loop[:1])], sides=0)['faces'])['faces']:
                f[old] = 0
    if shoe:
        for loop in rims(bm):
            p = np.array([v.co for v in loop])
            for _ in range(60):
                p = p * 0.5 + (np.roll(p, 1, 0) + np.roll(p, -1, 0)) * 0.25
            for v, q in zip(loop, p):
                v.co = Vector(q)
            ring, done = set(loop), set(loop)
            for depth in range(5):                          # the leather behind the rim comes along
                ring = {e.other_vert(v) for v in ring for e in v.link_edges} - done
                done |= ring
                for _ in range(6 - depth):
                    to = {v: v.co * 0.5 + sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges) * 0.5 for v in ring}
                    for v, q in to.items():
                        v.co = q
    if not shoe:
        even_rims(bm)
        even_hem(bm)                                        # last: a pleat still open below the line would open the skirt up to its top
    # The cloth keeps the side it had; a patch takes its side from the cloth it joins, face by face from the edge in. (Turning whole pieces fails where a patch joins two sheets that lie
    # the other way round: half a shirt came out inside out.)
    front = [f for f in bm.faces if f[old]]
    done = set(front)
    while front:
        ahead = []
        for f in front:
            for edge, vert in [(l.edge, l.vert) for l in f.loops]:
                for g in [g for g in edge.link_faces if g not in done]:
                    done.add(g)
                    if next(l.vert for l in g.loops if l.edge is edge) is vert:
                        g.normal_flip()
                    ahead.append(g)
        front = ahead
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    if closed:
        print(f'  {mesh.name}: {closed} false openings closed, {length:.2f} m of edge')


def over_arm(co, edges, body, arm, hand):
    """A sleeve has its arm in it. Cloth drawn closer to the body than the arm hangs leaves the arm outside, is then taken for the jacket's side, and stays behind when the arm goes up.
    Level by level, a sleeve is carried out until it holds the arm; one that already does is not moved."""
    limb, trunk = (arm > 0.5) & (hand < 0.3), arm < 0.02
    apart = lambda skin: np.sqrt(((body[skin][nearest(body[skin], co, 1)[0][:, 0]] - co) ** 2).sum(-1))
    sleeve = apart(limb) < apart(trunk)
    move, step = np.zeros_like(co), 0.025
    for side in (1, -1):
        cloth, skin = sleeve & (np.sign(co[:, 0]) == side), limb & (np.sign(body[:, 0]) == side)
        levels, shifts = [], []
        for z in np.arange(co[:, 2].min(), co[:, 2].max() + step, step):
            a, b = co[cloth & (abs(co[:, 2] - z) < step)][:, :2], body[skin & (abs(body[:, 2] - z) < step)][:, :2]
            if len(a) < 8 or len(b) < 8:
                continue
            off = (b.max(0) + b.min(0)) / 2 - (a.max(0) + a.min(0)) / 2
            slack = np.maximum((np.ptp(a, axis=0) - np.ptp(b, axis=0)) / 2 - 0.004, 0)        # the room the sleeve has round the arm
            levels.append(z)
            shifts.append(np.sign(off) * np.maximum(np.abs(off) - slack, 0))
        if levels:
            shifts = np.array(shifts)
            for axis in (0, 1):
                move[cloth, axis] = np.interp(co[cloth, 2], levels, shifts[:, axis])
    return co + smoothed(move, edges, 8)


def regions_of(key, co, normal, sleeve, tree, faces, body, arm, hand, limb, edges):
    """Which skin each point of a piece goes by: (points, skin) pairs. A sleeve goes by its arm, a trouser leg or the side of a skirt by the leg inside it and a shoe by its own foot,
    never by whatever lies nearest: between two thighs, or beside a hand, that is the wrong limb."""
    if key in ('top', 'inner'):
        return [(sleeve > 0.5, np.flatnonzero((arm > 0.02) & (hand < 0.3))), (sleeve <= 0.5, np.flatnonzero(~limb))]
    left = body[:, 0] >= 0
    if key == 'shoes':
        foot = body[:, 2] < 0.10 * np.ptp(body[:, 2])
        return [(co[:, 0] >= 0, np.flatnonzero(foot & left)), (co[:, 0] < 0, np.flatnonzero(foot & ~left))]
    side = np.sign(co[:, 0])
    for i, (p, n) in enumerate(zip(co, normal)):
        hit = tree.ray_cast(Vector(p) + Vector(n) * 0.01, -Vector(n), 0.25)
        if hit[0] is not None and hit[1].dot(Vector(n)) > 0:
            side[i] = np.sign(body[faces[hit[2]][0], 0])
    side = np.where(co[:, 2] < 0.27 * np.ptp(body[:, 2]), np.sign(co[:, 0]), side)       # below the knee the legs stand apart: a ray that meets the other one is wrong
    side = smoothed(side[:, None], edges, 12)[:, 0]
    legs = body[:, 2] < 0.47 * np.ptp(body[:, 2])
    high = co[:, 2] >= 0.47 * np.ptp(body[:, 2])
    return [(high, np.flatnonzero(~limb)), (~high & (side >= 0), np.flatnonzero(legs & left & ~limb)), (~high & (side < 0), np.flatnonzero(legs & ~left & ~limb))]


def crumbs(mesh):
    """Leaves the largest connected part of a piece."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(mesh)
    todo, parts = set(bm.verts), []
    while todo:
        part, stack = [], [todo.pop()]
        while stack:
            v = stack.pop()
            part.append(v)
            near = {e.other_vert(v) for e in v.link_edges} & todo
            todo -= near
            stack += near
        parts.append(part)
    parts.sort(key=len)
    bmesh.ops.delete(bm, geom=[v for part in parts[:-1] for v in part], context='VERTS')
    bm.to_mesh(mesh)
    bm.free()


def also_covered(pieces, known, body, posed, faces):
    """Skin of the trunk and the upper arms that lies under cloth the outfit's own list does not know, since `mend` made it: it would come through when the arm swings."""
    top = next(o for o in pieces if o['slot'] == 0)
    named = {g.index: g.name for g in body.vertex_groups}
    trunk = np.array([sum(g.weight for g in v.groups if named[g.group].startswith(('Hips', 'Spine', 'LeftShoulder', 'RightShoulder', 'LeftArm', 'RightArm'))) for v in body.data.vertices]) > 0.6
    mesh = bpy.data.meshes.new('skin')
    mesh.from_pydata(posed.tolist(), [], faces)
    normal, edges = vertex_normals(mesh), edge_array(mesh)
    trees = [bvh_of(coords(o.data), [tuple(p.vertices) for p in o.data.polygons]) for o in pieces if o['slot'] in (0, 1)]
    hit = known.copy()
    for i in np.flatnonzero(trunk & ~known):
        p, n = Vector(posed[i]), Vector(normal[i])
        hit[i] = any(t.ray_cast(p - n * 0.02, n, 0.12)[0] is not None for t in trees)
    far = np.where(~hit, 0.0, 1.0)
    long_ = np.linalg.norm(posed[edges[:, 0]] - posed[edges[:, 1]], axis=1)
    for _ in range(40):
        np.minimum.at(far, edges[:, 0], far[edges[:, 1]] + long_)
        np.minimum.at(far, edges[:, 1], far[edges[:, 0]] + long_)
    return known | (hit & (far > 0.045))


def feet_in(pieces, known, body, posed, faces):
    """The skin of the feet that a shoe really covers: under its leather, and 2 cm from any opening. Cut at the height of the heel, the instep of a low shoe was gone and its rim showed teeth
    of skin over a dark hole."""
    shoe = next((o for o in pieces if o['slot'] == SLOTS.index('shoes')), None)
    if shoe is None:
        return known
    named = {g.index: g.name for g in body.vertex_groups}
    foot = np.array([sum(g.weight for g in v.groups if named[g.group].endswith(('Foot', 'ToeBase'))) for v in body.data.vertices]) > 0.35
    mesh = bpy.data.meshes.new('skin')
    mesh.from_pydata(posed.tolist(), [], faces)
    normal, edges = vertex_normals(mesh), edge_array(mesh)
    tree = bvh_of(coords(shoe.data), [tuple(p.vertices) for p in shoe.data.polygons])
    out = known.copy()
    for i in np.flatnonzero(foot):
        p, n = Vector(posed[i]), Vector(normal[i])
        out[i] = tree.ray_cast(p - n * 0.012, n, 0.045)[0] is not None
    # A toe that comes through the leather is an island in what is covered; the ankle, or the instep of a low shoe, is no island but the way up the leg.
    label = np.where(foot & ~out, np.arange(len(out)), -1)
    pairs = edges[(label[edges] >= 0).all(1)]
    for _ in range(200):
        low = np.minimum(label[pairs[:, 0]], label[pairs[:, 1]])
        was = label.copy()
        np.minimum.at(label, pairs[:, 0], low)
        np.minimum.at(label, pairs[:, 1], low)
        if (was == label).all():
            break
    kinds_, sizes = np.unique(label[label >= 0], return_counts=True)
    if len(sizes):
        out |= np.isin(label, kinds_[sizes < 0.25 * sizes.max()])
    far = np.where(foot & ~out, 0.0, 1.0)
    long_ = np.linalg.norm(posed[edges[:, 0]] - posed[edges[:, 1]], axis=1)
    for _ in range(60):
        np.minimum.at(far, edges[:, 0], far[edges[:, 1]] + long_)
        np.minimum.at(far, edges[:, 1], far[edges[:, 0]] + long_)
    out[foot] = far[foot] > 0.02
    return out


def skirted(mesh):
    """A skirt has one opening at the bottom, trousers two. The one opening goes round both legs: trousers whose other hem came out closed are no skirt."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(mesh)
    low = [loop for loop in rims(bm) if len(loop) > 20 and np.mean([v.co.z for v in loop]) < 0.6]
    round_both = len(low) == 1 and min(v.co.x for v in low[0]) < -0.03 and max(v.co.x for v in low[0]) > 0.03
    bm.free()
    return round_both


def hung(share, bones, co, tall):
    """A skirt hangs from the hips and is pushed by both thighs. Point by point the nearest leg changes at the middle and the cloth would split there: across the figure one leg hands
    over to the other gently, and the further down, the more of it is the legs'."""
    at = {b: i for i, b in enumerate(bones)}
    down = np.clip((0.55 * tall - co[:, 2]) / (0.22 * tall), 0, 1)
    down = down * down * (3 - 2 * down)
    left = np.clip(co[:, 0] / 0.26 + 0.5, 0, 1)
    left = left * left * (3 - 2 * left)
    new = np.zeros_like(share)
    new[:, at['Hips']] = 1 - 0.8 * down
    new[:, at['LeftUpLeg']], new[:, at['RightUpLeg']] = 0.8 * down * left, 0.8 * down * (1 - left)
    mix = np.clip(down * 4, 0, 1)[:, None]
    return share * (1 - mix) + new * mix


def smoothstep(a):
    a = np.clip(a, 0, 1)
    return a * a * (3 - 2 * a)


def lapped(share, bones, co, middle, tall):
    """Cloth below the waist of somebody who sits. At the back it stays on the seat, handing over to the legs slowly as it does standing; in front it goes with the thighs from the hip
    and with the shins below the knee. With the hips' share left in it, it turned only part of the way and ended up under the thighs."""
    at = {b: i for i, b in enumerate(bones)}
    front = smoothstep(0.5 - (co[:, 1] - middle) / 0.14)
    slow = smoothstep((0.55 * tall - co[:, 2]) / (0.22 * tall))
    quick = smoothstep((0.56 * tall - co[:, 2]) / (0.10 * tall))
    down = slow + (quick - slow) * front
    left = smoothstep(co[:, 0] / 0.26 + 0.5)
    shin = smoothstep((0.29 * tall + 0.07 - co[:, 2]) / 0.14)
    new = np.zeros_like(share)
    new[:, at['Hips']] = 1 - down
    for side, much in (('Left', left), ('Right', 1 - left)):
        new[:, at[side + 'UpLeg']] = down * much * (1 - shin)
        new[:, at[side + 'Leg']] = down * much * shin
    mix = np.clip(np.maximum(slow, front * quick) * 4, 0, 1)[:, None]
    return share * (1 - mix) + new * mix


def over_lap(co, front, edges, posed, legs):
    """A skirt on somebody who sits lies on the lap. Weighted to both thighs alike, its front stays between them and they come up through it: what is in front and ends up under a leg is laid
    on top of it, and the cloth between the knees goes with the cloth on them."""
    tree = bvh_of(posed, legs)
    out = co.copy()
    for axis, way, most in ((2, Vector((0, 0, 1)), 0.24), (1, Vector((0, -1, 0)), 0.16)):      # over the thighs, then in front of the shins
        need = np.zeros(len(co))
        for i in np.flatnonzero(front):
            p = Vector(out[i])
            if tree.ray_cast(p, way, 0.2)[0] is None:
                continue
            far = tree.ray_cast(p + way * 0.5, -way, 0.5)[0]
            if far is not None:
                d = (far - p).dot(way) + 0.015
                need[i] = d if 0 < d < most else 0.0
        move = need.copy()
        for _ in range(140):                    # all round the skirt: stopped at the front, the lifted cloth pinched and tore at the hips
            move = np.maximum(need, smoothed(move[:, None], edges, 1)[:, 0])
        out[:, axis] += way[axis] * move
    return out


def keep_weights(obj, share, bones, limit=4):
    """The share each bone has in the cloth, decided where the outfit is tried on. In the person's own pose the hands hang beside the hips and nothing near a hem or a pocket
    tells whose cloth it is, so these are what the model ships."""
    top = np.argsort(-share, axis=1)[:, :limit]
    value = np.take_along_axis(share, top, 1)
    value = np.where(value < 0.01, 0, value)
    value /= value.sum(1, keepdims=True)
    groups = [obj.vertex_groups.new(name=b) for b in bones]
    for i, (row, v) in enumerate(zip(top.tolist(), value.tolist())):
        for b, x in zip(row, v):
            if x > 0:
                groups[b].add([i], x, 'REPLACE')
    obj['weighted'] = True


HARMONICS = 6      # of the angle about a leg: a section keeps its creases and loses its crumples


def harmonics(angle):
    return np.stack([np.ones_like(angle)] + [f(k * angle) for k in range(1, HARMONICS + 1) for f in (np.cos, np.sin)], -1)


CROPPED = 0.05      # a trouser hem drawn this far above the shoe is meant to show the ankle


def hem_legs(co, edges, rim, body, shoes, cropped=False):
    """Trouser legs as they should hang, in the fitting pose: below the knee the section is smooth and never widens downwards, and the hem is one line that rests on
    the instep in front and falls a little to the heel, whatever crumple the picture drew. A leg drawn to stop clearly above the shoe (`CROPPED`), or an outfit
    that says it is `cropped`, keeps its length. `rim` marks the points on an open edge."""
    tall = np.ptp(body[:, 2])
    knee = 0.27 * tall
    out = co.copy()
    for side in (1, -1):
        leg = (co[:, 0] * side > 0) & (co[:, 2] < knee)
        skin = body[(body[:, 0] * side > 0) & (body[:, 2] > 0.07) & (body[:, 2] < knee)]
        shoe = shoes[shoes[:, 0] * side > 0]
        if leg.sum() < 300 or len(shoe) < 100 or co[leg, 2].min() > 0.25 * tall:          # shorts, or nothing here
            continue
        # Cloth hangs straight: its middle runs on a line from its own middle at the knee to that above the shoe, not round the calf.
        def centre(z):
            band = co[leg & (np.abs(co[:, 2] - z) < 0.025)][:, :2]
            return (band.min(0) + band.max(0)) / 2 if len(band) > 60 else None
        low = np.percentile(co[leg, 2], 4)
        lower = max(low + 0.07, 0.13)
        up, down = centre(knee - 0.03), centre(lower)
        if up is None or down is None:
            continue
        t_ = np.clip((knee - 0.03 - co[:, 2]) / max(knee - 0.03 - lower, 1e-3), -0.2, 1.6)[:, None]
        at = up + (down - up) * t_
        d = co[:, :2] - at
        r, angle = np.linalg.norm(d, axis=1), np.arctan2(d[:, 1], d[:, 0])
        basis = harmonics(angle)

        def section(z):
            band = leg & (np.abs(co[:, 2] - z) < 0.025)
            return np.linalg.lstsq(basis[band], r[band], rcond=None)[0] if band.sum() > 60 else None
        above, below = section(knee - 0.03), section(lower)
        if above is None or below is None:
            continue
        below = below * min(1.0, above[0] / below[0])                                   # no wider at the ankle than at the knee
        t = np.clip(t_[:, 0], 0, 1)
        want = np.maximum((basis @ above) * (1 - t) + (basis @ below) * t, 0.035)
        much = np.clip((knee - 0.02 - co[:, 2]) / 0.08, 0, 1) * leg
        new_r = r + (want - r) * much
        out[leg, :2] = at[leg] + d[leg] * (new_r[leg] / np.maximum(r[leg], 1e-6))[:, None]
        # The hem. In front it rests on the shoe where the shoe stands under it, at the back it is lower by 2.5 cm: one break, and the whole shoe seen.
        foot = down
        front, back = foot[1] - (basis[:1] @ below)[0], foot[1] + below[0]
        under = shoe[(np.abs(shoe[:, 0] - foot[0]) < 0.035) & (np.abs(shoe[:, 1] - (foot[1] - below[0])) < 0.025)]
        top = float(np.clip(under[:, 2].max() if len(under) else 0.08, 0.06, 0.11))
        # Where the cloth ends now, all round the leg.
        bins = 36
        which = ((angle + np.pi) / (2 * np.pi) * bins).astype(int) % bins
        ends = np.array([co[leg & (which == k), 2].min() if (leg & (which == k)).any() else np.nan for k in range(bins)])
        ends = np.where(np.isnan(ends), np.nanmedian(ends), ends)
        ends = (ends + np.roll(ends, 1) + np.roll(ends, -1)) / 3
        if cropped or np.median(ends) > top + CROPPED:                                  # cropped as drawn: a level hem where it was
            line = np.full(len(co), max(np.median(ends), top))
        else:
            line = np.interp(out[:, 1], [foot[1] - below[0], foot[1] + below[0]], [top, top - 0.025])
        x = (angle + np.pi) / (2 * np.pi) * bins - 0.5
        end = np.interp(x, np.arange(-1, bins + 1), np.r_[ends[-1], ends, ends[0]])
        top_of = knee - 0.04
        move = leg & (co[:, 2] < top_of)
        share = np.clip((co[:, 2] - end) / np.maximum(top_of - end, 1e-3), 0, 1)
        out[move, 2] = (line + share * (top_of - line))[move]
        out[leg & rim & (co[:, 2] < end + 0.05), 2] = line[leg & rim & (co[:, 2] < end + 0.05)]
        # Behind and beside, the cloth goes outside the shoe: a high heel cup came through the back of the leg.
        high = shoe[shoe[:, 2] > 0.04]
        for i in np.flatnonzero(leg & (np.sin(angle) > -0.3) & (out[:, 2] < shoe[:, 2].max() + 0.01)):
            way = out[i, :2] - at[i]
            far = np.linalg.norm(way)
            q = high[np.abs(high[:, 2] - out[i, 2]) < 0.012][:, :2] - at[i]
            if len(q) and far > 1e-6:
                along = q @ way / far
                near = along[(along > 0) & (along ** 2 > 0.93 * (q ** 2).sum(1))]
                if len(near) and near.max() + 0.004 > far:
                    out[i, :2] = at[i] + way / far * min(near.max() + 0.004, far + 0.035)
    return out


def under_top(co, body, top, tri, sleeve):
    """A top that hangs over the trousers is worn over them: where it stands, the waist goes inside it, however the two pictures or the two pieces were drawn. Returns the points and, for
    each, how much it lies under the top (0 to 1). Tucked tops end at the waistband and take nothing."""
    tall = np.ptp(body[:, 2])
    trunk = bvh_of(top, tri[sleeve[tri].max(1) < 0.3])                     # never a sleeve: one hangs beside the hips
    heights = np.linspace(0.40 * tall, 0.68 * tall, 24)
    middle = [(p[:, 1].min() + p[:, 1].max()) / 2 for p in (body[(np.abs(body[:, 2] - z) < 0.02) & (np.abs(body[:, 0]) < 0.21)] for z in heights)]
    skin = trunk_of(body)
    out, share = co.copy(), np.zeros(len(co))
    for i in np.flatnonzero((co[:, 2] > heights[0]) & (co[:, 2] < heights[-1]) & (np.abs(co[:, 0]) < 0.23)):
        axis = Vector((0.0, float(np.interp(co[i, 2], heights, middle)), float(co[i, 2])))
        way = Vector(co[i]) - axis
        far = way.length
        if far < 1e-4:
            continue
        way /= far
        hit = trunk.ray_cast(axis, way, far + 0.05)
        if hit[0] is None:
            continue
        share[i] = 1
        room = hit[3] - 0.005
        if far > room:
            body_hit = skin.ray_cast(axis + way * 0.6, -way, 0.6)[0]           # from outside: the outermost skin that way
            floor_ = (body_hit - axis).length + 0.002 if body_hit is not None else 0.0
            out[i] = axis + way * min(far, max(room, floor_))
    return out, share


FACES_OF = [None]
TUCK = 0.07      # the waist runs on this far up under a top: a bend or a lifted arm never opens a gap between the two


def trunk_of(body):
    """The skin of the trunk alone: at the waist arms and hands hang beside it, and a ray from outside meets them first. A limit on the width does not tell them apart."""
    return bvh_of(body, FACES_OF[0])


def tuck(mesh, body):
    """The trousers' waist is carried on upwards from its open edge; `under_top` then lays it inside the top. Returns how many points there were and the open edge's own points:
    what nothing hangs over goes back to them, or it stands out as a tab."""
    import bmesh
    tall = np.ptp(body[:, 2])
    bm = bmesh.new()
    bm.from_mesh(mesh)
    waist = [loop for loop in rims(bm) if 0.45 * tall < np.mean([v.co.z for v in loop]) < 0.68 * tall]
    had, edge = len(bm.verts), np.zeros((0, 3))
    if waist:
        edge = np.array([v.co for v in max(waist, key=len)])
        loop = max(waist, key=len)
        edges = [bm.edges.get((a, b)) for a, b in zip(loop, loop[1:] + loop[:1])]
        skin = trunk_of(body)
        z = np.median([v.co.z for v in loop])
        belly = body[(np.abs(body[:, 2] - z) < 0.03) & (np.abs(body[:, 0]) < 0.21)]
        middle = (belly[:, 1].min() + belly[:, 1].max()) / 2
        for _ in range(3):
            made = bmesh.ops.extrude_edge_only(bm, edges=edges)['geom']
            for v in (g for g in made if isinstance(g, bmesh.types.BMVert)):
                v.co.z += TUCK / 3
                axis = Vector((0.0, middle, v.co.z))
                way = v.co - axis
                far = way.length
                way /= max(far, 1e-6)
                hit = skin.ray_cast(axis + way * 0.6, -way, 0.6)[0]           # from outside: the outermost skin that way
                if hit is not None:
                    v.co = axis + way * max(min(far, (hit - axis).length + 0.006), (hit - axis).length + 0.003)
            edges = [g for g in made if isinstance(g, bmesh.types.BMEdge)]
        bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    return had, edge


def worn(name, fitted, posed, weights, turns, arm, hand, faces, bones=(), axes=()):
    """The outfit's pieces on a person: `fitted` and `posed` are their skin in the fitting pose and in their own, `weights` its share in every bone and `turns` each bone's way from
    the one pose to the other (4 x 4). `arm` is each skin point's share in the arms, `hand` in the hands: a cuff goes with
    the forearm, not with the hand it lies on. Returns objects with the custom property `slot`."""
    file = np.load(os.path.join(WARDROBE, f'{name}.npz'))
    body, out = file['body'].astype(float), []
    shift, tree = fitted - body, bvh_of(body, faces)
    limb = arm > 0.5
    over, over_top = None, None
    for slot, key in enumerate(SLOTS):
        if key + '_co' not in file:
            continue
        co, tri = file[key + '_co'].astype(float), file[key + '_tri']
        lies = None
        mesh = bpy.data.meshes.new(key)
        mesh.from_pydata(co.tolist(), [], tri.tolist())
        mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
        obj = link(bpy.data.objects.new(key, mesh))
        if len(axes) and key != 'inner':
            mend(mesh, axes, key == 'shoes')
            mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
            co = coords(mesh).astype(float)
        if key == 'inner' and len(axes):                      # only the front of it is ever seen: scraps of its cuffs hang out of the sleeves
            crumbs(mesh)
            import bmesh
            bm = bmesh.new()
            bm.from_mesh(mesh)
            untie(bm)
            even_rims(bm)
            bm.to_mesh(mesh)
            bm.free()
            mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
            co = coords(mesh).astype(float)
        edges = edge_array(mesh)
        if key == 'bottom' and len(axes) and 'shoes_co' in file and not skirted(mesh):
            import bmesh
            bm = bmesh.new()
            bm.from_mesh(mesh)
            rim = np.array([v.is_boundary for v in bm.verts])
            bm.free()
            co = hem_legs(co, edges, rim, body, file['shoes_co'].astype(float), said(name).get('cropped', False))
            set_coords(mesh, co)
        if key == 'bottom' and len(axes) and over_top is not None and not skirted(mesh):
            FACES_OF[0] = [f for f in faces if max(max(arm[v], hand[v]) for v in f) < 0.2]
            had, edge = tuck(mesh, body)
            mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
            co, edges = coords(mesh).astype(float), edge_array(mesh)
            co, lies = under_top(co, body, over_top[0], over_top[1], over_top[3])
            bare = np.flatnonzero((np.arange(len(co)) >= had) & (lies == 0))
            if len(edge) and len(bare):
                co[bare] = edge[((co[bare, None, :2] - edge[None, :, :2]) ** 2).sum(-1).argmin(1)]
            set_coords(mesh, co)
        if key in ('top', 'inner'):
            co = over_arm(co, edges, body, arm, hand)
            set_coords(mesh, co)
        # Cloth goes with an arm only where the arm is inside it. A skirt beside a hand would otherwise be lifted by the hand.
        sleeve = np.zeros(len(co))
        if key in ('top', 'inner'):
            for i, (p, n) in enumerate(zip(co, vertex_normals(mesh))):
                hit = tree.ray_cast(Vector(p) + Vector(n) * 0.02, -Vector(n), 0.25)
                if hit[0] is not None:
                    sleeve[i] = limb[faces[hit[2]][0]]
            sleeve = smoothed(sleeve[:, None], edges, 25)[:, 0]
            if key == 'top':
                over = co, sleeve
            elif over is not None:                          # what lies under the jacket moves as the jacket does: a cuff's rim has no arm behind its normal
                near = nearest(over[0], co, 1)[0][:, 0]
                under = np.linalg.norm(over[0][near] - co, axis=1) < 0.05
                sleeve[under] = over[1][near[under]]
        at, w = np.empty((len(co), 16), int), np.empty((len(co), 16))
        for mine, skin in regions_of(key, co, vertex_normals(mesh), sleeve, tree, faces, body, arm, hand, limb, edges):
            if mine.any():
                near, w[mine] = nearest(body[skin], co[mine], 16)
                at[mine] = skin[near]
        off = co - smoothed((body[at] * w[..., None]).sum(1), edges, CARRY[0])
        was = co
        if key == 'top':
            co_was_top = co
        co = co + smoothed((shift[at] * w[..., None]).sum(1), edges, CARRY[0])
        share = smoothed((weights[at] * w[..., None]).sum(1), edges, CARRY[1])
        share /= share.sum(1, keepdims=True)
        if key == 'top':
            over_top = co_was_top, np.array([(f.vertices[0], f.vertices[i], f.vertices[i + 1]) for f in mesh.polygons for i in range(1, len(f.vertices) - 1)]), share, sleeve
        elif lies is not None:                          # what is under the top moves as the top does, or a bend opens the two
            torso = np.flatnonzero(over_top[3] < 0.3)                       # never a sleeve's weights
            near = nearest(over_top[0][torso], was, 4)
            theirs = (over_top[2][torso][near[0]] * near[1][..., None]).sum(1)
            much = smoothed(lies[:, None], edges, 15)
            share = share * (1 - much) + theirs * much
            share /= share.sum(1, keepdims=True)
        if len(bones) and key == 'bottom':              # trousers hang from the shin: with the foot's share the hem balloons as the heel lifts
            for s in ('Left', 'Right'):
                for part in ('Foot', 'ToeBase'):
                    if s + part in bones:
                        share[:, list(bones).index(s + 'Leg')] += share[:, list(bones).index(s + part)]
                        share[:, list(bones).index(s + part)] = 0
        skirt_like = len(bones) and (key == 'bottom' and skirted(mesh) or key == 'top' and 'bottom_co' not in file)
        sits, long_top = False, False
        if len(bones):
            at_bone = {b: i for i, b in enumerate(bones)}
            sits = max(abs(turns[at_bone[s + 'UpLeg']][2, 2]) for s in ('Left', 'Right')) < 0.5          # the thighs are nearer level than upright
            long_top = key == 'top' and np.percentile(was[sleeve < 0.3, 2], 2) < 0.42 * np.ptp(body[:, 2])   # a tunic reaches over the thighs as a skirt does
        if len(bones):
            if sits and (skirt_like or long_top):
                levels = np.linspace(0.3, 1.1, 9)
                middles = [(band[:, 1].min() + band[:, 1].max()) / 2 for band in (body[np.abs(body[:, 2] - z) < 0.03] for z in levels)]
                middle = np.interp(was[:, 2], levels, middles)
                arm_cloth = np.clip(sleeve * 3, 0, 1)[:, None]                            # a cuff hangs as low as the lap and is no part of it
                share = lapped(share, bones, was, middle, np.ptp(body[:, 2])) * (1 - arm_cloth) + share * arm_cloth
            elif skirt_like:
                share = hung(share, bones, was, np.ptp(body[:, 2]))
            keep_weights(obj, share, bones)
        blend = np.einsum('ij,jkl->ikl', share, turns)
        co = np.einsum('ikl,il->ik', blend[:, :3, :3], co) + blend[:, :3, 3]
        if sits and (skirt_like or long_top):
            leg = weights[:, [at_bone[s + n] for s in ('Left', 'Right') for n in ('UpLeg', 'Leg')]].sum(1) > 0.5
            front = (was[:, 1] < middle) & (was[:, 2] < 0.56 * np.ptp(body[:, 2])) & (sleeve < 0.3)
            co = over_lap(co, front, edges, posed, [f for f in faces if all(leg[v] for v in f)])
        set_coords(mesh, co)
        if key == 'top':
            mesh.attributes.new('sleeve', 'FLOAT', 'POINT').data.foreach_set('value', sleeve.astype(np.float32))
        if lies is not None:                                # `finish_outfit` keeps these inside the top
            mesh.attributes.new('under', 'FLOAT', 'POINT').data.foreach_set('value', lies.astype(np.float32))
        obj['slot'] = slot
        out.append(obj)
    return out


def shorten(pieces, known, body, posed, joints, what):
    """Short sleeves ('sleeve') and shorts ('leg'), one rule for every outfit: the garment on a limb is cut square across it, a little above the elbow or
    the knee, and the skin beyond the cut is no longer covered. `joints` are the posed joint places; the pieces and `known` are changed in place."""
    import bmesh
    groups = {g.name: g.index for g in body.vertex_groups}
    for kind in what:
        upper, lower, end, share = ('Arm', 'ForeArm', 'Hand', 0.78) if kind == 'sleeve' else ('UpLeg', 'Leg', 'Foot', 0.80)
        slots = (0, 3) if kind == 'sleeve' else (1,)
        for side in ('Left', 'Right'):
            a, b, c = (np.array(joints[side + n]) for n in (upper, lower, end))
            at, way = a + (b - a) * share, (b - a) / np.linalg.norm(b - a)

            def beyond(p):
                """Points past the cut that lie about this limb."""
                out = np.zeros(len(p), bool)
                for s, e in ((at, b), (b, c)):
                    d = e - s
                    t = np.clip((p - s) @ d / (d @ d), 0, 1)
                    out |= np.linalg.norm(p - s - t[:, None] * d, axis=1) < (0.085 if kind == 'sleeve' else 0.14)
                return out & ((p - at) @ way > 0)
            for obj in pieces:
                if obj['slot'] not in slots:
                    continue
                mesh = obj.data
                mine = beyond(coords(mesh).astype(float) + 0.0) | beyond(coords(mesh).astype(float) - way * 0.03)
                bm = bmesh.new()
                bm.from_mesh(mesh)
                bm.verts.ensure_lookup_table()
                faces = [f for f in bm.faces if any(mine[v.index] for v in f.verts)]
                geom = faces + list({e for f in faces for e in f.edges}) + list({v for f in faces for v in f.verts})
                if geom:
                    cut = bmesh.ops.bisect_plane(bm, geom=geom, plane_co=Vector(at), plane_no=Vector(way), dist=1e-5)
                    bm.verts.ensure_lookup_table()
                    gone = [v for v in bm.verts if beyond(np.array([v.co]))[0]]
                    bmesh.ops.delete(bm, geom=gone, context='VERTS')
                bm.to_mesh(mesh)
                bm.free()
                mesh.polygons.foreach_set('use_smooth', np.ones(len(mesh.polygons), bool))
            # Skin from 3 cm inside the new hem on is whole again.
            limb = [groups[n] for n in groups if n.split(':')[-1] in (side + upper, side + lower, side + end)]
            on = np.array([sum(g.weight for g in v.groups if g.group in limb) for v in body.data.vertices]) > 0.5
            known[on & ((posed - at) @ way > -0.03)] = False


def fit_report(pieces, body, posed, known, arm, hand, faces):
    """What is wrong with an outfit on a posed person, counted by ray: skin that stands out through cloth, lower or inner cloth that stands out
    through the top, and hands inside the clothes."""
    mesh = bpy.data.meshes.new('skin')
    mesh.from_pydata(posed.tolist(), [], faces)
    normal = vertex_normals(mesh)
    trees = {o['slot']: bvh_of(coords(o.data), [tuple(p.vertices) for p in o.data.polygons]) for o in pieces}
    named = {g.index: g.name for g in body.vertex_groups}
    head = np.array([sum(g.weight for g in v.groups if named[g.group].startswith(('Neck', 'Head'))) for v in body.data.vertices]) > 0.3
    left = np.flatnonzero(~known & ~head & (hand < 0.3))
    skin = sum(1 for i in left if any(t.ray_cast(Vector(posed[i]), -Vector(normal[i]), 0.012)[0] is not None for t in trees.values()))
    through, total = 0, 0
    if 0 in trees:
        for o in pieces:
            if o['slot'] in (1, 3):
                n = vertex_normals(o.data)
                for p, d in zip(coords(o.data), n):
                    hit = trees[0].ray_cast(Vector(p), -Vector(d), 0.025)
                    total += 1
                    through += hit[0] is not None and Vector(d).dot(hit[1]) > 0.5      # the same way round: it has come out through the outer cloth
    ways = [Vector(v) for v in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    inside = sum(1 for i in np.flatnonzero(hand > 0.8) if sum(any(t.ray_cast(Vector(posed[i]), w, 0.06)[0] is not None for t in trees.values()) for w in ways) >= 5)
    print(f'  fit: skin_through {skin} cloth_through {through} of {total} hands_inside {inside}')


if __name__ == '__main__':
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    make(*sys.argv[sys.argv.index('--') + 1:][:3])

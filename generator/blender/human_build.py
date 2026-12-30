"""Stage 3 of the hero humans: body, pose, garments, eyes, hair, baked light and levels of detail, one GLB each.

  blender -b --python blender/human_build.py -- [--only lookout] [--look <dir>] [--no-export]
Writes cache/humans/<id>.glb and <id>-fine.npz (the rest-pose skin for the texture stage, tools/skin.py).
"""
import json
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import adults
import human_cloth as cloth
import human_coverup as coverup
import human_face as face
import human_garment as garment
import human_hair as hair
import human_poses as poses
import staff_trim
from human_lib import (ROOT, WORK, Human, Poser, Seat, activate, bind, bvh_of, clear, coords, copy_weights, correct, curvature, evaluated_coords, freeze_pose, link, occlusion, open_uv, polygons, preview,
                       ramp, smooth_field, edge_array, set_coords, thickness, torso_and_legs, vertex_normals)

ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
SPEC = json.load(open(os.path.join(ROOT, 'assets', 'human-characters.json'), encoding='utf-8'))['characters']
# The skin atlas: body islands left, the head island right (tools/skin.py uses the same numbers).
ATLAS = {'width': 3072, 'height': 2048, 'body': (0, 2048, 0.0, 0.78, 0.0, 1.0), 'head': (2048, 1024, 0.636, 1.0, 0.145, 0.825)}


def arg(name, default=None):
    return ARGS[ARGS.index(name) + 1] if name in ARGS else default


def paint(obj, **channels):
    """Vertex data the shaders read, as a point colour: r, g, b, a in 0..1."""
    n = len(obj.data.vertices)
    data = np.ones((n, 4))
    for k, name in enumerate('rgba'):
        if name in channels:
            data[:, k] = np.clip(channels[name], 0, 1)
    old = obj.data.color_attributes.get('Color')
    if old:
        obj.data.color_attributes.remove(old)
    layer = obj.data.color_attributes.new('Color', 'FLOAT_COLOR', 'POINT')
    layer.data.foreach_set('color', data.ravel())
    obj.data.color_attributes.active_color = layer


def save_fine(human):
    """The skin at rest with its MakeHuman UVs: the texture stage places pores, blood and shade by where a texel lies on the body."""
    mesh = human.body.data
    mesh.calc_loop_triangles()
    tri = np.empty(len(mesh.loop_triangles) * 3, int)
    loops = np.empty(len(mesh.loop_triangles) * 3, int)
    mesh.loop_triangles.foreach_get('vertices', tri)
    mesh.loop_triangles.foreach_get('loops', loops)
    uv = np.empty(len(mesh.loops) * 2)
    mesh.uv_layers[0].data.foreach_get('uv', uv)
    owner = np.empty(len(mesh.loop_triangles), int)
    mesh.loop_triangles.foreach_get('polygon_index', owner)
    co = coords(mesh)
    joints = {b.name: np.array(b.head_local) for b in human.rig.data.bones}
    np.savez(os.path.join(WORK, f'{human.id}-fine.npz'), co=co, normal=vertex_normals(mesh), tri=tri.reshape(-1, 3), uv=uv.reshape(-1, 2)[loops].reshape(-1, 3, 2), head=human.head_faces[owner],
             hair=face.hairline_distance(co, human), scale=human.scale, eye_L=np.array(human.eyes['L']), eye_R=np.array(human.eyes['R']), eye_radius=human.eye_radius, **({} if human.ear_middle is None else {'ear': human.ear_middle}),
             **({'brow_L': human.brow_arcs['L'], 'brow_R': human.brow_arcs['R']} if human.brow_arcs else {}),
             joint_names=np.array(list(joints)), joint_head=np.array(list(joints.values())))


def atlas_uv(human):
    """Move the MakeHuman UVs into the two tiles of the skin atlas."""
    mesh = human.body.data
    uv = np.empty(len(mesh.loops) * 2)
    layer = mesh.uv_layers[0].data
    layer.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)
    count = np.empty(len(mesh.polygons), int)
    mesh.polygons.foreach_get('loop_total', count)
    head = np.repeat(human.head_faces, count)
    for kind, mask in (('body', ~head), ('head', head)):
        x, w, u0, u1, v0, v1 = ATLAS[kind]
        uv[mask, 0] = (x + (uv[mask, 0] - u0) / (u1 - u0) * w) / ATLAS['width']
        uv[mask, 1] = (uv[mask, 1] - v0) / (v1 - v0)
    layer.foreach_set('uv', uv.ravel())


def hide_under(body, garments, reach=0.05, margin=0.016, arms=False, known=None):
    """Delete skin that a garment covers with `margin` to spare on every side; on the arms only for sleeves (`arms`). An outfit of the wardrobe
    brings its own list of the points it covers (`known`)."""
    if known is not None:
        return drop_skin(body, known)
    trees = [bvh_of(coords(g.data), polygons(g.data)) for g in garments]
    co, n = coords(body.data), vertex_normals(body.data)

    def covered(p, d):
        return any(t.ray_cast(Vector(p), Vector(d), reach)[0] is not None for t in trees)
    under = np.array([covered(p + d * 0.0005, d) for p, d in zip(co, n)])
    limbs = {g.index for g in body.vertex_groups if any(k in g.name for k in ('Arm', 'Hand'))}
    # With sleeves the arms go too; the neck and face never do, though a collar stands within reach of the chin.
    keep = {g.index for g in body.vertex_groups if g.name in ('Neck', 'Head')} if arms else limbs
    under &= ~np.array([sum(g.weight for g in v.groups if g.group in keep) > 0.3 for v in body.data.vertices])
    edges = edge_array(body.data)
    length = np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1).mean()
    for _ in range(max(1, round(margin / length))):
        open_ = ~under
        grow = open_.copy()
        grow[edges[:, 0]] |= open_[edges[:, 1]]
        grow[edges[:, 1]] |= open_[edges[:, 0]]
        under = ~grow
    return drop_skin(body, under)


def drop_skin(body, under):
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.verts.ensure_lookup_table()
    doomed = [f for f in bm.faces if all(under[v.index] for v in f.verts)]
    gone = set(doomed)
    keep = np.array([any(f not in gone for f in v.link_faces) for v in bm.verts])
    bmesh.ops.delete(bm, geom=doomed, context='FACES')
    bm.to_mesh(body.data)
    bm.free()
    print(f'  {len(doomed)} covered skin faces removed')
    return keep


def subdivide_cloth(obj):
    m = obj.modifiers.new('Smooth', 'SUBSURF')
    m.levels = m.render_levels = 1
    m.boundary_smooth = 'PRESERVE_CORNERS'
    activate(obj)
    bpy.ops.object.modifier_apply(modifier=m.name)
    obj.data.polygons.foreach_set('use_smooth', np.ones(len(obj.data.polygons), bool))


def dressed_whole(style):
    return style == 'duty' or style in garment.outfits()


def dress(human, pose, rng):
    """Pose the body and drape its garments. Returns the garments and the longer hair, and the head's turn."""
    style = human.spec['wear']
    body, rig = human.body, human.rig
    rest, collide = coords(body.data).copy(), torso_and_legs(body)
    joints = {b.name: b.head_local.copy() for b in rig.data.bones}
    correct(body, rig)
    made_up = style in garment.outfits()
    if not made_up and style not in ('duty', 'sarong', 'bikini', 'boardshorts', 'lifeguard-suit'):
        raise SystemExit(f'no outfit {style}: {sorted(garment.outfits())}')
    if made_up:                                      # an outfit from the wardrobe is tried on first, in the pose it was made in
        poses.fitting(Poser(rig), human)
        fitted, tried = evaluated_coords(body), {b.name: b.matrix.copy() for b in rig.pose.bones}
        for b in rig.pose.bones:
            b.matrix_basis.identity()
    pose(Poser(rig), human)
    posed = evaluated_coords(body)
    seat = Seat(human.spec['seat']) if 'seat' in human.spec else None
    human.contact = None
    if seat:
        normal = vertex_normals(body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
        posed = human.contact = seat.press(posed, normal, edge_array(body.data))
    made = []
    # Each bone's turn from rest to the pose, in the armature's axes: a runtime that drives the skeleton from another rig needs the rest pose back.
    human.turns = {b.name: (b.matrix @ rig.data.bones[b.name].matrix_local.inverted()).to_3x3() for b in rig.pose.bones}
    head = rig.pose.bones['Head']
    turn = np.array((head.matrix @ rig.data.bones['Head'].matrix_local.inverted()).to_3x3())
    now = {b.name: (rig.matrix_world @ b.head).copy() for b in rig.pose.bones}
    if style in ('sarong', 'bikini'):
        suit, trim = cloth.swimwear(human, rest, posed, collide, joints, low=0.022 if style == 'sarong' else 0.0)
        made = [suit, trim]
        if style == 'sarong':
            made = [suit, *cloth.sarong(human, posed, collide, now)]
            made.insert(1, made.pop(1))
            made.append(trim)
            # u tells the garments apart: 0 the suit, 1 the wrap, 2 the knot, 3 the cords
    if made_up:
        known = human.under = garment.covered(style, body)
        bones = [b.name for b in rig.pose.bones if b.name in body.vertex_groups]
        weights = np.stack([cloth.group_weight(body, b) for b in bones], -1)
        weights /= np.maximum(weights.sum(1, keepdims=True), 1e-6)
        turns = np.array([np.array(rig.pose.bones[b].matrix @ tried[b].inverted()) for b in bones])
        place = {n: np.array(m.translation) for n, m in tried.items()}
        axes = [(place[a], place[b]) for a, b in (('Hips', 'Spine1'), ('Spine1', 'Neck'), ('Neck', 'Head'), *((sd + a, sd + b) for sd in ('Left', 'Right') for a, b in
                (('Arm', 'ForeArm'), ('ForeArm', 'Hand'), ('Hand', 'HandMiddle1'), ('UpLeg', 'Leg'), ('Leg', 'Foot'))))]
        axes += [(place['Hips'], place['Hips'] * [1, 1, 0])]          # a skirt's hem goes round no leg, but round what hangs between them
        laid = garment.worn(style, fitted, posed, weights, turns, cloth.arm_weight(body, 'Left') + cloth.arm_weight(body, 'Right'), cloth.hand_weight(body), polygons(body.data), bones, axes)
        known = human.under = garment.feet_in(laid, garment.also_covered(laid, known, body, posed, polygons(body.data)), body, posed, polygons(body.data))
        for piece in laid:                     # a skirt swings: the leg stays whole to well above its hem
            if piece['slot'] == 0 and garment.skirted(piece.data):
                hem = min(v.co.z for v in piece.data.vertices)
                known[(posed[:, 2] > hem - 0.10) & (posed[:, 2] < hem + 0.10)] = False
                if max(abs(turns[bones.index(s + 'UpLeg')][2, 2]) for s in ('Left', 'Right')) < 0.5:        # sitting: the skirt lies on the lap, the thighs under it stay
                    known[cloth.group_weight(body, 'LeftUpLeg') + cloth.group_weight(body, 'RightUpLeg') > 0.5] = False
        if human.spec.get('short'):
            garment.shorten(laid, known, body, posed, now, human.spec['short'])
        made = cloth.finish_outfit(laid, body, rest, posed, joints, known)
        if style == 'cover-up':
            made = coverup.extras(human, made, rest, posed, collide, joints, now)
        if os.environ.get('GENERATOR_FIT'):
            garment.fit_report(made, body, posed, known, cloth.arm_weight(body, 'Left') + cloth.arm_weight(body, 'Right'), cloth.hand_weight(body), polygons(body.data))
        made += staff_trim.add(style, made, now)          # the staff's cuff lines and emblem, on the outfits that ask for them
    if style == 'duty':
        made = cloth.duty(human, rest, posed, joints, now)
    if style == 'lifeguard-suit':
        made = cloth.lifeguard_suit(human, rest, posed, collide, joints, now)
    if style == 'boardshorts':
        shorts, pins, info = cloth.board_shorts(rest, collide, posed, joints, human.height)
        drape = cloth.Drape(collide, rest, posed)
        drape.run(shorts, pins, 24, 40)
        drape.remove()
        cloth.shorts_uv(shorts, info)
        made += cloth.finish_shorts(shorts, info, bvh_of(posed, collide))
    long_hair, planes = None, []
    if seat:
        # The sling under the head, in the head's frame at rest, for the hair to lie on.
        back = (head.matrix @ rig.data.bones['Head'].matrix_local.inverted()).inverted()
        point, up = seat.plane(now['Head'].y + 0.10)
        planes = [(back @ point, (back.to_3x3() @ up).normalized())]
    if human.spec['hair'] and human.spec['hair'] not in face.SHELLS and human.spec['hair'] not in hair.STYLES:
        raise SystemExit(f"no haircut {human.spec['hair']}")
    if human.spec['hair'] in hair.STYLES:
        long_hair = hair.STYLES[human.spec['hair']](human, rest, Matrix(turn.tolist()), rng, planes)
    return made, long_hair, turn


def parted(human, objects, blockers):
    """Open sky with the arms 34 degrees off the sides and the feet apart, for points that keep their order: every object bends with the rig, is baked and goes back. The directions are
    turned back with the bone that has most of the point."""
    rig = human.rig
    axis = {n: Matrix.Rotation(np.radians(a), 3, 'Y') for n, a in (('LeftArm', -34), ('RightArm', 34), ('LeftUpLeg', -7), ('RightUpLeg', 7))}
    everything = list({o.name: o for o in [*objects, *blockers]}.values())
    before = {o.name: coords(o.data).copy() for o in everything}
    for o in everything:
        if not any(m.type == 'ARMATURE' for m in o.modifiers):
            bind(o, rig)
    for n, turn in axis.items():
        b = rig.pose.bones[n]
        about = Matrix.Translation(b.head)
        b.matrix = about @ turn.to_4x4() @ about.inverted() @ b.matrix
        bpy.context.view_layer.update()
    moved = {o.name: evaluated_coords(o) for o in everything}
    for o in everything:
        set_coords(o.data, moved[o.name])
    baked = occlusion(objects, blockers)
    for b in rig.pose.bones:
        b.matrix_basis.identity()
    for o in everything:
        set_coords(o.data, before[o.name])
    out = []
    for o, (sky, way) in zip(objects, baked):
        names, way = {g.index: g.name for g in o.vertex_groups}, way.copy()
        for i, v in enumerate(o.data.vertices):
            if v.groups:
                top = names[max(v.groups, key=lambda g: g.weight).group]
                for root, part in (('Arm', ('Arm', 'ForeArm', 'Hand')), ('UpLeg', ('UpLeg', 'Leg', 'Foot', 'ToeBase'))):
                    side = 'Left' if top.startswith('Left') else 'Right' if top.startswith('Right') else ''
                    if side and top[len(side):].startswith(part):
                        way[i] = np.array(axis[side + root].transposed()) @ way[i]
                        break
        out.append((sky, way))
    return out


def lit_edge(obj, rim, value, way, width=0.018):
    """Open sky of a garment's first 18 mm from its edges, taken from the cloth further in."""
    co, uv, loops = coords(obj.data), np.empty(len(obj.data.loops) * 2), np.empty(len(obj.data.loops), int)
    obj.data.uv_layers['UVMap'].data.foreach_get('uv', uv)
    obj.data.loops.foreach_get('vertex_index', loops)
    main = np.zeros(len(co), bool)
    main[loops[uv[::2] < 9.9]] = True                               # the first garment of the mesh; buckles and cords keep their own
    edge, inside = KDTree(len(rim)), np.empty(len(co))
    for i, p in enumerate(rim):
        edge.insert(p, i)
    edge.balance()
    for i, p in enumerate(co):
        inside[i] = edge.find(p)[2]
    source = np.flatnonzero(main & (inside >= width))
    tree = KDTree(len(source))
    for k, i in enumerate(source):
        tree.insert(co[i], k)
    tree.balance()
    out, value, way = value, value.copy(), way.copy()
    for i in np.flatnonzero(main & (inside < width)):
        near = sorted((source[k] for _c, k, _d in tree.find_n(co[i], 12)), key=lambda k: -out[k])[:6]
        value[i], way[i] = value[near].mean(), way[near].mean(0)
    return value, way


def light(human, parts, shells, blockers, apart=False):
    """Bake open sky, its mean direction, thickness and curvature into the vertices."""
    body = human.body
    kinds = [k for k in ('cloth', 'eyes', 'hair') if not (shells and k == 'hair')]
    if apart:                                        # what an arm or a leg shades only while it hangs there must not stay in the cloth when they walk
        baked = parted(human, [body, *(parts[k] for k in kinds)], blockers)
    else:
        baked = occlusion([body, *(parts[k] for k in kinds)], blockers)

    def settle(obj, value, way, steps):
        edges = edge_array(obj.data)
        open_uv(obj, smooth_field(way, edges, len(way), steps))
        return smooth_field(value, edges, len(value), steps)
    tied = not shells and parts['hair'].get('tied')
    if tied:                                         # drawn back, the hair lies on the skin and its edge is open: its shade would draw a black line along the whole hairline
        bare = occlusion([body], [o for o in blockers if o is not parts['hair']])[0]
        baked = [(0.25 * baked[0][0] + 0.75 * np.maximum(baked[0][0], bare[0]), bare[1]), *baked[1:]]
    sky = settle(body, *baked[0], 2)
    paint(body, r=sky, g=thickness(body), b=0.5 + curvature(body) / 400)
    for key, (value, way) in zip(kinds, baked[1:]):
        obj = parts[key]
        if key == 'cloth' and getattr(human, 'rim', None) is not None:      # the turned edge of a tight suit lies in its own shade: it takes the light of the cloth beside it
            value, way = lit_edge(obj, human.rim, value, way)
        value = settle(obj, value, way, 1)
        if key == 'hair':                            # each card has its own light, dark at the root: on light hair they show like feathers. Hair shares it with what lies round it
            co, step = coords(obj.data), 0.008 * human.scale
            cell, back = np.unique(np.floor(co / step).astype(int), axis=0, return_inverse=True)
            back = back.ravel()
            mean, count = np.bincount(back, value) , np.bincount(back)
            tree = KDTree(len(cell))
            for i, p in enumerate(cell):
                tree.insert((p + 0.5) * step, i)
            tree.balance()
            wide = np.empty(len(cell))
            for i, p in enumerate(cell):
                near = [f[1] for f in tree.find_range((p + 0.5) * step, step * 1.8)]
                wide[i] = mean[near].sum() / count[near].sum()
            value = 0.35 * value + 0.65 * wide[back]
            if tied:                                 # locks that lie close on each other share their light; a buried one must not show as a dark spot
                value = np.maximum(value, 0.55)
        old = np.ones(len(value) * 4)
        if obj.data.color_attributes.get('Color'):
            obj.data.color_attributes['Color'].data.foreach_get('color', old)
        old = old.reshape(-1, 4)
        paint(obj, r=value, g=old[:, 1], b=old[:, 2], a=old[:, 3])
    for obj in (shells or {}).values():
        open_uv(obj, vertex_normals(obj.data))


def rest_on(seat, obj):
    """Hair that would reach the sling lies on it: the last 8 mm above it are pressed together, so the cards keep their order and none passes through."""
    co = coords(obj.data)
    floor = seat.height(co[:, 0], co[:, 1])
    d = co[:, 2] - floor
    low = d < 0.008
    co[low, 2] = floor[low] + 0.0015 + 0.0065 * np.exp(np.maximum((d[low] - 0.008) / 0.0065, -12))
    set_coords(obj.data, co)


def ground_shade(human, blockers, seat):
    """What the figure takes from the sky on the surface that carries it: a sheet of small cells with the cover in the red channel, only where there is any."""
    step = 0.022
    if seat:
        xs, ys = np.arange(-seat.half, seat.half + 1e-6, step), np.arange(-seat.z[-1], -seat.z[0], step)
    else:
        co = coords(human.body.data)
        feet = co[co[:, 2] < co[:, 2].min() + 0.10]                            # the lowest 10 cm: a seated figure's feet may rest on a footrest
        xs, ys = (np.arange(feet[:, k].min() - 0.35, feet[:, k].max() + 0.35, step) for k in (0, 1))
    x, y = np.meshgrid(xs, ys)
    x, y = x.ravel(), y.ravel()
    z = seat.height(x, y) + 0.0006 if seat else np.full(len(x), 0.004)
    w = len(xs)
    quads = [(j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i) for j in range(len(ys) - 1) for i in range(w - 1)]
    mesh = bpy.data.meshes.new('shade')
    mesh.from_pydata(np.c_[x, y, z].tolist(), [], quads)
    obj = link(bpy.data.objects.new('shade_lod0', mesh))
    sky, _way = occlusion([obj], blockers, reach=0.45, rays=64)[0]
    cover = smooth_field(1 - sky, edge_array(mesh), len(sky), 2)
    edge = np.minimum.reduce([x - xs[0], xs[-1] - x, y - ys[0], ys[-1] - y])
    cover = np.clip(cover - 0.02, 0, 1) * np.clip(edge / 0.04, 0, 1)
    paint(obj, r=cover)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if max(cover[v.index] for v in f.verts) < 0.015], context='FACES')
    bm.to_mesh(mesh)
    bm.free()
    return obj


def breath_shape(body, human):
    """A full breath: the ribs swell to the front and sides, the belly a little, nothing where she lies on them."""
    names = {g.index: g.name for g in body.vertex_groups}
    share = {'Spine2': 1.0, 'Spine1': 0.9, 'Spine': 0.45, 'LeftShoulder': 0.5, 'RightShoulder': 0.5}
    weight = np.array([sum(g.weight * share.get(names[g.group], 0) for g in v.groups) for v in body.data.vertices])
    co, n = coords(body.data), vertex_normals(body.data)
    edges = edge_array(body.data)
    chest = human.rig.data.bones['Spine2']
    up = np.array((chest.tail_local - chest.head_local).normalized())
    side = np.array((human.rig.data.bones['LeftArm'].head_local - human.rig.data.bones['RightArm'].head_local).normalized())
    front = np.cross(side, up)
    if front @ np.array([0, -1, 0.5]) < 0:
        front = -front
    facing = n @ front
    out = np.clip(0.35 + 0.75 * facing, 0, 1) * weight
    move = front[None] * (0.0062 * out)[:, None] + up[None] * (0.0030 * weight * np.clip(facing, 0, 1))[:, None] + (n @ side)[:, None] * side[None] * (0.0022 * weight)[:, None]
    return smooth_field(move, edges, len(co), 12)


def add_shape(obj, name, offset, basis=False):
    """A morph target that moves the vertices by `offset`."""
    if not obj.data.shape_keys:
        obj.shape_key_add(name='Basis')
    key = obj.shape_key_add(name=name)
    key.data.foreach_set('co', (coords(obj.data) + offset).ravel())
    key.value = 0


def carried_by(points, skin, field):
    """What the nearest skin does, at points that stand on it: brows, lashes and the wet line in an expression."""
    tree = KDTree(len(skin))
    for i, p in enumerate(skin):
        tree.insert(p, i)
    tree.balance()
    out = np.empty((len(points), 3))
    for k, p in enumerate(points):
        near = tree.find_n(p, 4)
        w = np.array([1 / (d + 0.0005) for _c, _i, d in near])
        out[k] = (field[[i for _c, i, _d in near]] * w[:, None]).sum(0) / w.sum()
    return out


def join(name, objects):
    """One mesh of several, so a character costs one draw per material. The whole part of u over 10 tells garments apart."""
    for k, o in enumerate(objects):
        layer = o.data.uv_layers.active.data
        uv = np.empty(len(o.data.loops) * 2)
        layer.foreach_get('uv', uv)
        uv[::2] += 10 * o.get('slot', k)
        layer.foreach_set('uv', uv)
        o.data.uv_layers.active.name = 'UVMap'
    activate(*objects)
    if len(objects) > 1:
        bpy.ops.object.join()
    objects[0].name = objects[0].data.name = name
    return objects[0]


def triangles(obj):
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


def restore_directions(source, copy):
    """Directions are stored as octahedral pairs, which jump where the octahedron is folded (all that faces the back): the decimation averages across the jump. Each
    vertex takes the pair of the nearest vertex of the source that faces the same way."""
    tree = KDTree(len(source.data.vertices))
    for i, v in enumerate(source.data.vertices):
        tree.insert(v.co, i)
    tree.balance()
    was, now = vertex_normals(source.data), vertex_normals(copy.data)
    pick = np.empty(len(copy.data.vertices), int)
    for i, v in enumerate(copy.data.vertices):
        near = tree.find_n(v.co, 8)
        pick[i] = next((j for _c, j, _d in near if was[j] @ now[i] > 0.4), near[0][1])
    for name in ('Open', 'Strand'):
        a, b = source.data.uv_layers.get(name), copy.data.uv_layers.get(name)
        if not a or not b:
            continue
        loops, uv = np.empty(len(source.data.loops), int), np.empty(len(source.data.loops) * 2)
        source.data.loops.foreach_get('vertex_index', loops)
        a.data.foreach_get('uv', uv)
        value = np.empty((len(source.data.vertices), 2))
        value[loops] = uv.reshape(-1, 2)
        loops = np.empty(len(copy.data.loops), int)
        copy.data.loops.foreach_get('vertex_index', loops)
        b.data.foreach_set('uv', value[pick[loops]].ravel())


def without_lining(obj, out):
    """For the lower levels: no turned-in hems, which a coarse mesh cannot keep behind the cloth, and the cloth `out` metres further from the skin for the same reason."""
    copy = obj.copy()
    copy.data = obj.data.copy()
    link(copy)
    if copy.data.shape_keys:
        activate(copy)
        bpy.ops.object.shape_key_remove(all=True)
    bm = bmesh.new()
    bm.from_mesh(copy.data)
    layer = bm.verts.layers.float.get('Lining')
    if layer:
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if v[layer] > 0.5], context='VERTS')
    bm.normal_update()
    for v in bm.verts:
        v.co += v.normal * out
    bm.to_mesh(copy.data)
    bm.free()
    return copy


def reduced(obj, name, target, keep=None):
    """A decimated copy with its weights, UVs and baked light. `keep` (per vertex, 0 to 1) holds the vertices that matter, such as those along a seam."""
    copy = obj.copy()
    copy.data = obj.data.copy()
    link(copy)
    copy.name = copy.data.name = name
    for m in list(copy.modifiers):
        copy.modifiers.remove(m)
    if copy.data.shape_keys:
        activate(copy)
        bpy.ops.object.shape_key_remove(all=True)
    ratio = target / triangles(copy)
    if ratio < 1:
        m = copy.modifiers.new('Reduce', 'DECIMATE')
        m.ratio = ratio
        m.use_collapse_triangulate = True
        if keep is not None:
            group = copy.vertex_groups.new(name='Loose')
            for i, k in enumerate(keep):
                group.add([i], float(1 - k), 'REPLACE')
            m.vertex_group = 'Loose'
        activate(copy)
        bpy.ops.object.modifier_apply(modifier=m.name)
        restore_directions(obj, copy)
        if keep is not None:
            copy.vertex_groups.remove(copy.vertex_groups['Loose'])
    return copy


# Long hair by level: pieces along a card, of how many cards one is kept, and how much wider that one is.
CARDS = {1: (8, 2, 1.45), 2: (6, 3, 2.0), 3: (5, 6, 3.2)}


def fewer_cards(obj, name, pieces, every, wider):
    """Long hair with fewer points along each card and fewer, wider cards. Collapsing edges, as `reduced` does, eats whole cards of it and lays the crown bare."""
    copy = obj.copy()
    copy.data = obj.data.copy()
    link(copy)
    copy.name = copy.data.name = name
    copy.modifiers.clear()
    strips, bm = np.array(copy['strips']).reshape(-1, 4), bmesh.new()
    del copy['strips']
    bm.from_mesh(copy.data)
    bm.verts.ensure_lookup_table()
    layers = list(bm.loops.layers.uv.values())
    uvs = {v.index: [tuple(v.link_loops[0][u].uv) for u in layers] for v in bm.verts}
    for f in bm.faces[:]:
        bm.faces.remove(f)
    for n, (start, rows, across, short) in enumerate(strips):
        if n % every or short and every > 1:
            continue
        last = None
        for r in sorted({round(x) for x in np.linspace(0, rows - 1, (2 if short else pieces) + 1)}):
            a, b = (bm.verts[int(start + r * across + k)] for k in (0, across - 1))
            middle = (a.co + b.co) / 2
            a.co, b.co = middle + (a.co - middle) * wider, middle + (b.co - middle) * wider
            if last:
                f = bm.faces.new((last[0], last[1], b, a))
                f.smooth = True
                for loop in f.loops:
                    for u, at in zip(layers, uvs[loop.vert.index]):
                        loop[u].uv = at
            last = a, b
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(copy.data)
    bm.free()
    return copy


# Triangles per level (near, medium, far): the skin, the clothes, the hair. Level 0 is what the builder makes, with the cloth held to its own budget.
LEVELS = {'skin': (30000, 8000, 1900), 'cloth': (9000, 3000, 700), 'hair': (9000, 3200, 700)}
CLOTH_HERO = 30000


def rigid_pieces(obj):
    """Stiff trim (the duty jacket's shoulder badge, human_cloth.RIGID; a whistle, a watch) takes one set of skin weights, the mean over its points, so it moves as a piece. Weighted
    point by point, a badge near the shoulder takes chest weights on one edge and arm weights on the other and is torn into a sliver when the arm reaches across."""
    from human_cloth import RIGID
    marks = [g for g in obj.vertex_groups if g.name.startswith(RIGID)]
    pieces = {g.name: [v for v in obj.data.vertices if any(h.group == g.index and h.weight > 0.5 for h in v.groups)] for g in marks}
    own = {g.index for g in marks}
    for name, members in pieces.items():
        if not members:
            continue
        total = {}
        for v in members:
            for g in v.groups:
                if g.group not in own:
                    total[g.group] = total.get(g.group, 0.0) + g.weight
        top = sorted(((k, w / len(members)) for k, w in total.items()), key=lambda t: -t[1])[:4]
        top = [(k, w) for k, w in top if w > 0.05]
        norm = sum(w for _k, w in top)
        ids = [v.index for v in members]
        for g in obj.vertex_groups:
            if g.index not in own:
                g.remove(ids)
        for k, w in top:
            obj.vertex_groups[k].add(ids, w / norm, 'REPLACE')
        print(f'{obj.name}, {name}: {len(ids)} points on ' + ', '.join(f'{obj.vertex_groups[k].name} {w / norm:.2f}' for k, w in top))
    for name in pieces:
        obj.vertex_groups.remove(obj.vertex_groups[name])


def collider(body, rig, cid):
    """The whole skin in the shipped pose with its weights, for the cloth of the walk (tools/cloth_walk.py): under the clothes the model itself has none. glTF axes."""
    bones = [b.name for b in rig.data.bones]
    row = {g.index: bones.index(g.name) for g in body.vertex_groups if g.name in bones}
    at, w = np.zeros((len(body.data.vertices), 4), np.int16), np.zeros((len(body.data.vertices), 4), np.float32)
    for v in body.data.vertices:
        best = sorted(((g.weight, row[g.group]) for g in v.groups if g.group in row), reverse=True)[:4]
        for k, (weight, bone) in enumerate(best):
            at[v.index, k], w[v.index, k] = bone, weight
    body.data.calc_loop_triangles()
    tri = np.empty(len(body.data.loop_triangles) * 3, np.int32)
    body.data.loop_triangles.foreach_get('vertices', tri)
    co = coords(body.data)
    np.savez_compressed(os.path.join(WORK, f'{cid}-collider.npz'), co=np.c_[co[:, 0], co[:, 2], -co[:, 1]].astype(np.float32), tri=tri.reshape(-1, 3), at=at, weight=w / np.maximum(w.sum(1, keepdims=True), 1e-6), bones=np.array(bones))


def levels(parts, rig, suit=1):
    """The lower levels of detail. Eyes are kept to the medium level, lashes and brows to the near one: past that they are in the skin's texture."""
    made = []
    for key, budget in LEVELS.items():
        for k, target in enumerate(budget, 1):
            source = parts[key]
            if key == 'hair' and parts.get('shells'):
                source = parts['shells'][k]
                copy = reduced(source, f'hair_lod{k}', 10 ** 9)
            elif key == 'hair' and 'strips' in source:
                copy = fewer_cards(source, f'hair_lod{k}', *CARDS[k])
            else:
                if key == 'cloth':
                    source = without_lining(source, (0.001, 0.002, 0.004)[k - 1])
                copy = reduced(source, f'{key}_lod{k}', target * (suit if key == 'cloth' else 1))
                if key == 'cloth':
                    bpy.data.objects.remove(source)
            made.append(copy)
    for k in (1, 2):
        made.append(reduced(parts['eyes'], f'eyes_lod{k}', 1200 if k == 1 else 240))
    made.append(reduced(parts['fibres'], 'fibres_lod1', 10 ** 9))
    for o in made:
        bind(o, rig)
    return made


def resolved(cid):
    """(whose body, the spec): an entry with `actor` is that person, as the same build of body, face, hair and skin maps, in other clothes and another pose."""
    c = SPEC[cid]
    if 'actor' not in c:
        return cid, c
    a = SPEC[c['actor']]
    own = {k: v for k, v in a.items() if k not in ('seat', 'wear')}          # what she lies on and wears belong to the scene, not the person
    return c['actor'], {**own, **{k: v for k, v in c.items() if k not in ('actor', 'about', 'look')}, 'look': {**a['look'], **c.get('look', {})}}


def pose_of(cid):
    if cid in poses.POSES:
        return poses.POSES[cid]
    named = SPEC[cid].get('pose')
    if named not in poses.SHARED:
        raise SystemExit(f'{cid}: no pose. Give the entry "pose": one of {sorted(poses.SHARED)}, or add a function to human_poses.py')
    return poses.SHARED[named]


def build(cid, look=None):
    clear()
    body_of, spec = resolved(cid)
    adults.check(cid, spec)
    human = Human(body_of, spec)
    rng = face.fibre_rng(human)
    if body_of == cid:                        # the skin maps are made from this; an actor's are already there
        save_fine(human)
    parts = {'eyes': face.eyeballs(human)}
    lash, lash_move = face.lashes(human, rng)
    parts['tears'], tear_move = face.tear_line(human)
    brow = face.brows(human, rng)
    lash_move = np.r_[lash_move, np.zeros((len(brow.data.vertices), 3))]
    parts['fibres'] = join('fibres', [lash, brow])
    look_moves = {(part, name): carried_by(coords(parts[part].data), coords(human.body.data), field) for name, field in human.looks.items() for part in ('fibres', 'tears')}
    cropped = face.SHELLS.get(human.spec['hair'])
    shells = None
    if cropped:
        parts['hair'] = face.cropped_shells(human, **cropped)
        shells = {k: face.cropped_shells(human, n, budget=b, **cropped) for k, n, b in ((1, 9, 700), (2, 5, 420), (3, 2, 260))}
    atlas_uv(human)
    garments, long_hair, turn = dress(human, pose_of(cid), rng)
    if long_hair:
        parts['hair'] = long_hair
    # Everything on the head follows the Head bone; displacements of the blink and the directions of the hairs turn with it.
    carried = [*parts.values(), *(shells or {}).values()]
    for obj in carried:
        bind(obj, human.rig)
    closed = human.closed @ turn.T
    looks = {name: field @ turn.T for name, field in human.looks.items()}
    moves = {'fibres': lash_move @ turn.T, 'tears': tear_move @ turn.T}
    across = np.empty(len(parts['fibres'].data.vertices) * 4)
    parts['fibres'].data.color_attributes['Color'].data.foreach_get('color', across)
    across = across.reshape(-1, 4)
    across[:, :3] = (across[:, :3] - 0.5) @ turn.T + 0.5
    parts['fibres'].data.color_attributes['Color'].data.foreach_set('color', across.ravel())
    freeze_pose(human.rig, [human.body, *carried])
    if human.contact is not None:
        set_coords(human.body.data, human.contact)
    parts['cloth'] = join('cloth', garments)
    if 'seat' in human.spec and not cropped:
        rest_on(Seat(human.spec['seat']), parts['hair'])
    made_up = human.spec['wear'] in garment.outfits()
    known = human.under if made_up or human.spec['wear'] == 'lifeguard-suit' else None          # the skin it covers, listed by whoever made it
    shader = human.body
    if known is not None:                            # skin that an outfit takes away must not shade the cloth it stood out of
        shader = human.body.copy()
        shader.data = human.body.data.copy()
        drop_skin(shader, known)
        bpy.context.scene.collection.objects.link(shader)
    # A guest's hands stay at her waist: what they shade is there, and is baked as she stands.
    light(human, parts, {0: parts['hair'], **shells} if cropped else None, [shader, parts['cloth']] + ([] if cropped else [parts['hair']]), apart=made_up and human.spec['wear'] != 'cover-up')
    if known is not None:
        bpy.data.meshes.remove(shader.data)
    seat = Seat(human.spec['seat']) if 'seat' in human.spec else None
    shade = ground_shade(human, [human.body, parts['cloth']] + ([] if cropped else [parts['hair']]), seat)
    for key in ('tears', 'fibres'):
        open_uv(parts[key], vertex_normals(parts[key].data))
    paint(parts['tears'])
    # Weights come from the whole skin: under a suit, the skin left after hiding is the hands and neck, and the sleeves would follow them.
    whole = human.body.copy()
    whole.data = human.body.data.copy()
    collider(whole, human.rig, cid)
    if getattr(human, 'sink', None) is not None:
        set_coords(human.body.data, coords(human.body.data) - vertex_normals(human.body.data) * human.sink[:, None])
    keep = hide_under(human.body, [parts['cloth']], arms=dressed_whole(human.spec['wear']), known=known)
    human.closed = closed[keep]
    human.looks = {name: field[keep] for name, field in looks.items()}
    budget = CLOTH_HERO * (2 if human.spec['wear'] in ('lifeguard-suit', 'cover-up') else 1.0 if made_up else 3 if dressed_whole(human.spec['wear']) else 1)       # a whole suit at the skin's own density; decimating it mottles the cloth
    if triangles(parts['cloth']) > budget:
        baked = np.empty(len(parts['cloth'].data.vertices) * 4)
        parts['cloth'].data.color_attributes['Color'].data.foreach_get('color', baked)
        parts['cloth'] = reduced(parts['cloth'], 'cloth_fit', budget, 1 - ramp(baked.reshape(-1, 4)[:, 1], 0.15, 0.4))
    if not made_up:                                  # an outfit of the wardrobe brings its own, from the fitting
        copy_weights(parts['cloth'], whole, even=0.010 if human.spec.get('flex') else 0.0)
    bpy.data.meshes.remove(whole.data)
    rigid_pieces(parts['cloth'])
    bind(parts['cloth'], human.rig)
    parts['skin'] = human.body
    parts['shells'] = shells
    lower = [] if '--no-export' in ARGS or '--near-only' in ARGS else levels(parts, human.rig, 2 if dressed_whole(human.spec['wear']) else 1)
    add_shape(human.body, 'blink', human.closed)
    ribs = breath_shape(human.body, human)
    add_shape(human.body, 'breath', ribs, basis=True)
    for name, field in human.looks.items():
        add_shape(human.body, name, field)
    tree = KDTree(len(ribs))
    for i, p in enumerate(coords(human.body.data)):
        tree.insert(p, i)
    tree.balance()
    worn = []
    for p in coords(parts['cloth'].data):
        near = tree.find_n(p, 4)
        w = np.array([1 / (d + 0.003) for _c, _i, d in near])
        worn.append((ribs[[i for _c, i, _d in near]] * w[:, None]).sum(0) / w.sum())
    add_shape(parts['cloth'], 'breath', np.array(worn))
    for name, move in moves.items():
        add_shape(parts[name], 'blink', move)
    for (part, name), move in look_moves.items():
        add_shape(parts[part], name, move @ turn.T)
    meshes = [parts[k] for k in ('skin', 'cloth', 'eyes', 'fibres', 'tears', 'hair')]
    floor = min(coords(human.body.data)[:, 2].min(), 0.01)
    print(f'{cid}: floor {floor:.4f}, ' + ', '.join(f'{o.name} {triangles(o)}' for o in meshes + lower))
    if look:
        shade.hide_render = True
        for o in lower:
            o.hide_render = True
        for o in (shells or {}).values():
            o.hide_render = True
        preview(look, *poses.VIEWS[cid])
    if '--no-export' in ARGS:
        return
    for key in ('skin', 'cloth', 'eyes', 'fibres', 'tears', 'hair'):
        parts[key].name = parts[key].data.name = f'{key}_lod0'
    meshes.append(shade)
    for o in meshes + lower:
        o.parent = human.rig
        o.data.materials.clear()
        names = [c.name for c in o.data.color_attributes]
        o.data.color_attributes.active_color_index = o.data.color_attributes.render_color_index = names.index('Color')
    # What the runtime needs to know of the face: the head's turn in the pose (glTF axes are made of it there) and the eyes.
    human.rig['headTurn'] = [float(v) for v in turn.ravel()]
    human.rig['floor'] = float(floor)
    human.rig['eyeRadius'] = float(human.eye_radius)
    # glTF's axes are Blender's (x, z, -y): a turn M becomes C M C^T.
    c = Matrix(((1, 0, 0), (0, 0, 1), (0, -1, 0)))
    human.rig['poseTurns'] = {name: [float(v) for row in (c @ m @ c.transposed()) for v in row] for name, m in human.turns.items()}
    activate(human.rig, *meshes, *lower)
    bpy.ops.export_scene.gltf(filepath=os.path.join(WORK, cid + '.glb'), export_format='GLB', use_selection=True, export_materials='NONE', export_vertex_color='ACTIVE', export_all_vertex_colors=False,
                              export_animations=False, export_skins=True, export_morph=True, export_morph_normal=False, export_influence_nb=4, export_def_bones=False, export_extras=True)


if __name__ == '__main__':
    only = arg('--only')
    for cid in SPEC:
        if not only or cid in only.split(','):
            build(cid, arg('--look'))

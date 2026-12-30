"""Stage 1 of the hero humans: the inputs of the wrap.

Writes cache/humans/<name>.npz: the two CC0 Blender Studio sculpts, the neutral MakeHuman body of each sex and every character of
assets/human-characters.json, all MakeHuman ones posed like the sculpts. Run by build.ps1.
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import adults  # noqa: E402
from human_mpfb import P, ROOT, HumanService, TargetService, activate, aim, collapse, skull_top, update

OUT = os.path.join(ROOT, 'cache', 'humans')
BUNDLE = os.path.join(ROOT, 'cache', 'blender-bases', 'human-base-meshes-bundle-v1.4.1', 'human_base_meshes_bundle.blend')
TARGETS = os.path.join(ROOT, 'cache', 'mpfb-src', 'mpfb2-2.0.17', 'src', 'mpfb', 'data', 'targets')
SPEC = json.load(open(os.path.join(ROOT, 'assets', 'human-characters.json'), encoding='utf-8'))
# Joint positions read off the sculpts in gridded orthographic views (metres, left side; the figures face -y).
POSE = {
    'male': dict(height=1.69, shoulder=(0.178, 0.0, 1.36), elbow=(0.277, 0.012, 1.115), wrist=(0.367, -0.075, 0.885), knuckle=(0.402, -0.105, 0.805), toe=(0.235, -0.155, 0.02), ankle=(0.19, 0.0, 0.08)),
    'female': dict(height=1.6395, shoulder=(0.165, 0.0, 1.33), elbow=(0.270, 0.030, 1.065), wrist=(0.352, -0.060, 0.860), knuckle=(0.385, -0.085, 0.785), toe=(0.205, -0.14, 0.02), ankle=(0.165, 0.0, 0.08)),
}


def mesh_arrays(obj):
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    co = np.empty(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get('co', co)
    matrix = np.array(obj.matrix_world)
    co = co.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]
    mesh.calc_loop_triangles()
    tri = np.empty(len(mesh.loop_triangles) * 3, int)
    mesh.loop_triangles.foreach_get('vertices', tri)
    evaluated.to_mesh_clear()
    return co, tri.reshape(-1, 3)


def sculpts():
    for name in ('male', 'female'):
        with bpy.data.libraries.load(BUNDLE) as (source, target):
            target.objects = [x for x in source.objects if x.startswith(f'GEO-body_{name}_realistic')]
        root = next(o for o in target.objects if '.eye' not in o.name)
        for o in target.objects:
            bpy.context.collection.objects.link(o)
        update()
        shift = Vector((root.matrix_world.translation.x, root.matrix_world.translation.y, 0))
        eyes = {'eye_' + o.name[-1]: np.array(o.matrix_world.translation - shift) for o in target.objects if '.eye' in o.name}
        for m in root.modifiers:
            if m.type == 'MULTIRES':
                m.levels = 2
        update()
        co, tri = mesh_arrays(root)
        np.savez(os.path.join(OUT, f'sculpt-{name}.npz'), co=co - np.array(shift), tri=tri, **eyes)
        for o in list(target.objects):
            bpy.data.objects.remove(o)


def human(sex, macro, targets=None):
    """The MakeHuman body with macro values and extra targets, its Mixamo-compatible rig, in MakeHuman's own pose."""
    info = TargetService.get_default_macro_info_dict()
    for key, value in macro.items():
        info[key] = {'asian': 0.0, 'caucasian': 0.0, 'african': 0.0, **value} if key == 'race' else value
    info['gender'] = 1.0 if sex == 'male' else 0.0
    body = HumanService.create_human(macro_detail_dict=info)
    for name, weight in (targets or {}).items():
        TargetService.load_target(body, os.path.join(TARGETS, name + '.target.gz'), weight=weight, name=name.split('/')[-1])
    rig = HumanService.add_builtin_rig(body, 'mixamo')
    collapse(body)
    return rig, body


def sculpt_pose(rig, body, sex, scale):
    """Scale to the sculpt and turn arms, hands and feet to where the sculpt has them."""
    rig.scale = (scale,) * 3
    update()
    activate(rig, body)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    pose = {k: Vector(v) if isinstance(v, tuple) else v for k, v in POSE[sex].items()}
    activate(rig)
    bpy.ops.object.mode_set(mode='POSE')
    for side, sx in (('Left', 1), ('Right', -1)):
        def d(a, b):
            v = pose[b] - pose[a]
            return Vector((v.x * sx, v.y, v.z))
        aim(rig, side + 'Arm', side + 'ForeArm', d('shoulder', 'elbow'))
        aim(rig, side + 'ForeArm', side + 'Hand', d('elbow', 'wrist'))
        aim(rig, side + 'Hand', side + 'HandMiddle1', d('wrist', 'knuckle'))
        aim(rig, side + 'Foot', side + 'ToeBase', d('ankle', 'toe'))
    bpy.ops.object.mode_set(mode='OBJECT')
    update()


def joints(rig):
    names = [b.name[len(P):] for b in rig.pose.bones]
    return names, np.array([list(rig.matrix_world @ b.head) for b in rig.pose.bones]), np.array([list(rig.matrix_world @ b.tail) for b in rig.pose.bones]), \
        np.array([names.index(b.parent.name[len(P):]) if b.parent else -1 for b in rig.pose.bones])


def weights(body, names):
    out = np.zeros((len(body.data.vertices), len(names)), np.float32)
    slot = {g.index: names.index(g.name[len(P):]) for g in body.vertex_groups if g.name.startswith(P) and g.name[len(P):] in names}
    for v in body.data.vertices:
        for g in v.groups:
            if g.group in slot:
                out[v.index, slot[g.group]] = g.weight
    return out / np.maximum(out.sum(1, keepdims=True), 1e-9)


def main():
    only = sys.argv[sys.argv.index('--only') + 1].split(',') if '--only' in sys.argv else None
    os.makedirs(OUT, exist_ok=True)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    sculpts()
    scales = {}
    jobs = [(f'neutral-{s}', s, SPEC['neutral'], {}) for s in ('male', 'female')]
    # Closed lids: the MakeHuman expression units on the neutral body; the builder turns the difference into the blink morph.
    closed = {'caucasian': 1.0}
    jobs += [(f'closed-{s}', s, SPEC['neutral'], {f'expression/units/{r}/eye-{e}-closure': w for r, w in closed.items() for e in ('left', 'right')}) for s in ('male', 'female')]
    jobs += [(cid, c['base'], c['macro'], c['targets']) for cid, c in SPEC['characters'].items() if 'actor' not in c]
    if only:                                     # a new person: their own body, and the neutral one it is measured against
        need = {SPEC['characters'][c]['base'] for c in only if c in SPEC['characters'] and 'actor' not in SPEC['characters'][c]}
        jobs = [j for j in jobs if j[0] in only or j[0] in {f'neutral-{s}' for s in need} or (j[0] in {f'closed-{s}' for s in need} and not os.path.exists(os.path.join(OUT, j[0] + '.npz')))]
    for name, sex, macro, targets in jobs:
        rig, body = human(sex, macro, targets)
        if name.startswith('neutral'):
            scales[sex] = POSE[sex]['height'] / skull_top(body)
        sculpt_pose(rig, body, sex, scales[sex])
        co, tri = mesh_arrays(body)
        names, head, tail, parent = joints(rig)
        me = body.data
        loops = np.array([l.vertex_index for l in me.loops])
        uv = np.array([tuple(l.uv) for l in me.uv_layers[0].data])
        size = np.array([p.loop_total for p in me.polygons])
        adults.check(name, SPEC['characters'].get(name, {}))
        np.savez(os.path.join(OUT, name + '.npz'), co=co, tri=tri, loops=loops, uv=uv, size=size, joint_names=np.array(names), joint_head=head, joint_tail=tail, joint_parent=parent, weights=weights(body, names))
        print(name, co.shape, co.max(0))
        for o in (body, rig):
            bpy.data.objects.remove(o, do_unlink=True)


if __name__ == '__main__':
    main()

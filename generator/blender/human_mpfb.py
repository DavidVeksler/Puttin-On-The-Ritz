"""What the first stage needs of MPFB2, which tools/fetch_sources.py installs in a private Blender profile."""
import importlib
import os
import sys

import bpy
from mathutils import Matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
P = 'mixamorig:'


def mpfb(module, key):
    for name in list(sys.modules):
        if name.endswith(module):
            return getattr(importlib.import_module(name), key)
    raise RuntimeError('MPFB2 is not installed: run tools/fetch_sources.py and set BLENDER_USER_RESOURCES')


HumanService = mpfb('mpfb.services.humanservice', 'HumanService')
TargetService = mpfb('mpfb.services.targetservice', 'TargetService')


def activate(obj, *others):
    bpy.ops.object.mode_set(mode='OBJECT') if bpy.context.object and bpy.context.object.mode != 'OBJECT' else None
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in (obj, *others):
        o.select_set(True)
    bpy.context.view_layer.objects.active = obj


def collapse(obj):
    """Apply shape keys (mix) and every modifier except the armature, so the mesh is plain geometry."""
    activate(obj)
    if obj.data.shape_keys:
        bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
    for m in list(obj.modifiers):
        if m.type == 'ARMATURE':
            continue
        bpy.ops.object.modifier_apply(modifier=m.name)


def update():
    bpy.context.view_layer.update()


def aim(rig, bone, end_bone, direction):
    """Rotate pose bone `bone` about its head so its head -> `end_bone` head points along `direction` (armature space)."""
    update()
    pb = rig.pose.bones[P + bone]
    head = pb.head.copy()
    end = rig.pose.bones[P + end_bone].head.copy() if isinstance(end_bone, str) else end_bone
    q = (end - head).normalized().rotation_difference(direction.normalized())
    pb.matrix = Matrix.Translation(head) @ q.to_matrix().to_4x4() @ Matrix.Translation(-head) @ pb.matrix
    update()


def skull_top(body):
    w = body.matrix_world
    return max((w @ v.co).z for v in body.data.vertices)

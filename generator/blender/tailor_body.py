"""A person's whole body for modelled clothes (pipeline/tailor): the skin in the fitting pose and in the pose the model ships in, its bone weights, and each bone's way from the one to the other.
  blender -b --python blender/tailor_body.py -- <id> <out.npz>
Blender's axes: the figure faces -y, its left side is +x, z is up."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import human_cloth as cloth
import human_poses as poses
from human_build import pose_of, resolved
from human_lib import Human, Poser, clear, correct, evaluated_coords

cid, out = sys.argv[sys.argv.index('--') + 1:][:2]
clear()
human = Human(*resolved(cid))
body, rig = human.body, human.rig
correct(body, rig)
names = [b.name for b in rig.pose.bones if b.name in body.vertex_groups]
weights = np.stack([cloth.group_weight(body, b) for b in names], -1)
weights /= np.maximum(weights.sum(1, keepdims=True), 1e-6)
found = {}
for name, pose in (('fitted', poses.fitting), ('posed', pose_of(cid))):
    pose(Poser(rig), human)
    found[name] = evaluated_coords(body)
    found[name + '_bones'] = np.array([np.array(rig.pose.bones[b].matrix) for b in names])
    for b in rig.pose.bones:
        b.matrix_basis.identity()
body.data.calc_loop_triangles()
tri = np.empty(len(body.data.loop_triangles) * 3, np.int32)
body.data.loop_triangles.foreach_get('vertices', tri)
turns = found['posed_bones'] @ np.linalg.inv(found['fitted_bones'])
np.savez_compressed(out, fitted=found['fitted'].astype(np.float32), posed=found['posed'].astype(np.float32), weights=weights.astype(np.float32), turns=turns, joints=found['fitted_bones'][:, :3, 3],
                    bones=np.array(names), tri=tri.reshape(-1, 3))

"""Authored poses of the hero humans. Angles in degrees, positions in metres for a figure facing -y with the left side at +x."""


import json
import math
import os
import random

import numpy as np
from mathutils import Matrix, Quaternion, Vector

from human_lib import Mirrored, Seat, evaluated_coords, update


def lookout(p, human):
    """He stands at ease with his weight on the left leg, the right knee soft and the foot turned out, a hand on his hip, half turned to her at his right.
    (Written for the other side and mirrored.)"""
    p = Mirrored(p)
    k = human.scale / 1.0483
    foot_r, foot_l = p.head('RightFoot').copy(), p.head('LeftFoot').copy()
    # Weight over the right foot: the pelvis moves across, the right hip rides high, the chest leans back over it.
    p.shift('Hips', (-0.062 * k, 0.0, -0.016 * k))
    p.turn('Hips', (0, 1, 0), 5.0)
    p.turn('Hips', (0, 0, 1), 5.0)
    p.turn('Hips', (1, 0, 0), -2.0)
    p.turn('Spine', (0, 1, 0), -4.0)
    p.turn('Spine1', (0, 1, 0), -4.0)
    p.turn('Spine2', (0, 1, 0), -2.0)
    p.turn('Spine1', (0, 0, 1), 3.0)
    p.turn('Spine2', (1, 0, 0), 3.0)
    p.limb('RightUpLeg', 'RightLeg', 'RightFoot', (-0.095 * k, foot_r.y + 0.01, foot_r.z), (-0.12, -1, 0))
    p.plant('RightFoot', yaw=3)
    p.limb('LeftUpLeg', 'LeftLeg', 'LeftFoot', (0.175 * k, foot_l.y - 0.115, foot_l.z), (0.35, -1, 0))
    p.plant('LeftFoot', yaw=16)
    p.turn('RightShoulder', (0, 1, 0), -3)
    p.turn('LeftShoulder', (0, 1, 0), 3)
    # The left arm hangs, a little behind the hip line, elbow soft.
    p.aim('LeftArm', 'LeftForeArm', (0.25, 0.07, -1))
    p.aim('LeftForeArm', 'LeftHand', (0.10, -0.20, -1))
    p.aim('LeftHand', 'LeftHandMiddle1', (0.02, -0.24, -1))
    p.fingers('Left', 14, thumb=(0, 6))
    # The right hand on the hip, thumb behind.
    hip = p.head('RightUpLeg')
    p.limb('RightArm', 'RightForeArm', 'RightHand', (hip.x - 0.118 * k, hip.y + 0.03, hip.z + 0.115 * k), (-1, 0.75, -0.1))
    p.aim('RightHand', 'RightHandMiddle1', (0.42, -0.72, -0.5))
    p.fingers('Right', 16, thumb=(0, 10))
    p.turn('Neck', (0, 0, 1), 8)
    p.turn('Head', (0, 0, 1), 11)
    p.turn('Head', (0, 1, 0), 3)
    p.turn('Head', (1, 0, 0), 3)



def companion(p, human):
    """She stands at his right with her weight on the outer, right leg; the left knee falls in a little, the head is turned and lifted to him. One hand lies on the
    sarong at her thigh, the other arm hangs."""
    k = human.scale
    foot_r, foot_l = p.head('RightFoot').copy(), p.head('LeftFoot').copy()
    p.shift('Hips', (-0.048 * k, 0.0, -0.012 * k))
    p.turn('Hips', (0, 1, 0), 6.0)
    p.turn('Hips', (0, 0, 1), 4.0)
    p.turn('Hips', (1, 0, 0), -3.0)
    p.turn('Spine', (0, 1, 0), -5.0)
    p.turn('Spine1', (0, 1, 0), -4.5)
    p.turn('Spine2', (0, 1, 0), -2.0)
    p.turn('Spine1', (0, 0, 1), 4.0)
    p.turn('Spine2', (1, 0, 0), 2.0)
    p.limb('RightUpLeg', 'RightLeg', 'RightFoot', (-0.072 * k, foot_r.y + 0.015, foot_r.z), (-0.05, -1, 0))
    p.plant('RightFoot', yaw=-4)
    p.limb('LeftUpLeg', 'LeftLeg', 'LeftFoot', (0.085 * k, foot_l.y - 0.085, foot_l.z), (-0.12, -1, 0))
    p.plant('LeftFoot', yaw=12)
    p.turn('LeftShoulder', (0, 1, 0), 4)
    p.turn('RightShoulder', (0, 1, 0), -2)
    # The left arm hangs, the elbow soft and a little behind.
    p.aim('LeftArm', 'LeftForeArm', (0.20, 0.16, -1))
    p.aim('LeftForeArm', 'LeftHand', (0.02, -0.16, -1))
    p.aim('LeftHand', 'LeftHandMiddle1', (-0.06, -0.12, -1))
    p.fingers('Left', 15, thumb=(0, 8))
    # The right hand rests on the front of the thigh.
    p.aim('RightArm', 'RightForeArm', (-0.34, 0.10, -1))
    p.aim('RightForeArm', 'RightHand', (0.18, -0.62, -0.92))
    p.aim('RightHand', 'RightHandMiddle1', (0.12, -0.28, -0.95))
    p.fingers('Right', 12, thumb=(0, 8))
    p.turn('Neck', (0, 0, 1), 10)
    p.turn('Head', (0, 0, 1), 16)
    p.turn('Head', (1, 0, 0), -7)
    p.turn('Head', (0, 1, 0), -5)



def reclining(p, human):
    """She lies back on the raised end of the sling: one knee drawn up and leaning out, the other leg long with the foot fallen outwards, a hand on her ribs, the other
    beside her hip, the head turned a little to the light. Each part is lowered until it rests."""
    k, seat = human.scale, Seat(human.spec['seat'])
    body, bones = human.body, [g.name for g in human.body.vertex_groups]
    owner = np.array([bones[max(v.groups, key=lambda g: g.weight).group] if v.groups else '' for v in body.data.vertices])

    def gap(*names):
        """The clearance of the lowest few points of some bones' skin over the sling."""
        co = evaluated_coords(body)[np.isin(owner, names)]
        return float(np.sort(co[:, 2] - seat.height(co[:, 0], co[:, 1]))[:30].mean())
    p.turn('Hips', (1, 0, 0), -71)
    hip = p.head('Hips')
    p.shift('Hips', (0.015 * k, 0.03 - hip.y, 0.17 - hip.z))
    p.turn('Hips', (0, 0, 1), 3.0)
    p.turn('Spine', (1, 0, 0), 4)
    p.turn('Spine1', (1, 0, 0), 4)
    p.turn('Spine1', (0, 1, 0), 3)
    for _ in range(4):
        p.shift('Hips', (0, 0, -(gap('Hips', 'LeftUpLeg', 'RightUpLeg', 'Spine') + 0.022)))
        for leg in ('LeftUpLeg', 'RightUpLeg'):
            p.aim(leg, leg.replace('Up', ''), (0.10 if leg[0] == 'L' else -0.16, -1, 0.30))
        p.turn('Spine', (1, 0, 0), -math.degrees((gap('Spine2', 'LeftShoulder', 'RightShoulder', 'Spine1') + 0.010) / 0.30))
    hip_l, hip_r = p.head('LeftUpLeg').copy(), p.head('RightUpLeg').copy()
    # The right leg lies long, the knee a little soft, the foot fallen out.
    z = 0.10
    for _ in range(4):
        y = hip_r.y - 0.80 * k
        p.limb('RightUpLeg', 'RightLeg', 'RightFoot', (-0.17 * k, y, z), (-0.45, 0, 1))
        p.aim('RightFoot', 'RightToeBase', (-0.42, -0.50, 0.80))
        z -= gap('RightFoot', 'RightLeg', 'RightToeBase') + 0.005
    # The left knee is drawn up, the sole flat on the sling.
    z = 0.12
    for _ in range(4):
        p.limb('LeftUpLeg', 'LeftLeg', 'LeftFoot', (0.13 * k, hip_l.y - 0.42 * k, z), (0.30, -0.25, 1))
        p.plant('LeftFoot', yaw=10)
        z -= gap('LeftFoot', 'LeftToeBase') + 0.004
    p.turn('LeftToeBase', (1, 0, 0), 4)
    for _ in range(3):
        p.turn('Neck', (1, 0, 0), -math.degrees((gap('Head') + 0.006) / 0.20) * 0.8)
    p.turn('Head', (0, 0.5, 0.86), 9)
    p.turn('Neck', (1, 0, 0), -math.degrees((gap('Head') + 0.006) / 0.20) * 0.8)
    # The right hand lies on her ribs, the left arm on the sling beside her.
    chest, hips = p.head('Spine1').copy(), p.head('Hips').copy()
    middle = chest.lerp(hips, 0.35)
    p.limb('RightArm', 'RightForeArm', 'RightHand', (middle.x - 0.105 * k, middle.y - 0.015, middle.z + 0.135 * k), (-1, 0.35, -0.55))
    p.aim('RightHand', 'RightHandMiddle1', (0.93, -0.30, 0.02))
    p.fingers('Right', 13, thumb=(0, 6))
    z = p.head('LeftArm').z - 0.12
    p.turn('LeftForeArm', p.head('LeftHand') - p.head('LeftForeArm'), -50)
    for _ in range(4):
        p.limb('LeftArm', 'LeftForeArm', 'LeftHand', (0.300 * k, hips.y - 0.02, z), (1, 0.55, 0.05))
        p.aim('LeftHand', 'LeftHandMiddle1', (0.10, -1, -0.03))
        z -= gap('LeftHand', 'LeftForeArm', 'LeftHandPinky1', 'LeftHandPinky2', 'LeftHandPinky3', 'LeftHandIndex3', 'LeftHandMiddle3', 'LeftHandRing3') + 0.003
    p.fingers('Left', 20, thumb=(0, 10))


RIG_POSES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'human-rig-poses.json')
GLTF = Matrix(((1, 0, 0), (0, 0, 1), (0, -1, 0)))           # Blender's axes to glTF's: (x, z, -y)


def from_rig(p, human, cid):
    """The pose a resident rig holds at one instant of a scene (assets/human-rig-poses.json, written by the scene that uses it): each bone turned from rest as
    the rig's joint is, the hips where the rig's are, the wrists on the rig's wrists with the elbows towards the rig's. The runtime does
    the same arithmetic every frame, so this bind pose is the rig's middle and the skin deforms least where the scene spends its time."""
    snap = json.load(open(RIG_POSES, encoding='utf-8'))[cid]
    turns, at = snap['turns'], snap['at']
    to_blender = lambda v: GLTF.transposed() @ Vector(v)
    turn = {k: GLTF.transposed() @ Quaternion((q[3], q[0], q[1], q[2])).to_matrix() @ GLTF for k, q in turns.items()}
    rig = p.rig
    for name in turns:
        if name not in rig.pose.bones:
            continue
        head = to_blender(at['Hips']) if name == 'Hips' else p.head(name)
        rig.pose.bones[name].matrix = Matrix.Translation(head) @ (turn[name] @ p.rest[name].to_3x3()).to_4x4()
        update()
    for sd in ('Left', 'Right'):
        hand_was = turn[f'{sd}Hand'] @ p.rest[f'{sd}Hand'].to_3x3()
        fore_was = turn[f'{sd}ForeArm'] @ p.rest[f'{sd}ForeArm'].to_3x3()
        wrist, elbow = to_blender(at[f'{sd}Hand']), to_blender(at[f'{sd}ForeArm'])
        shoulder = p.head(f'{sd}Arm')
        p.limb(f'{sd}Arm', f'{sd}ForeArm', f'{sd}Hand', wrist, elbow - (shoulder + wrist) / 2)
        fore_now = rig.pose.bones[f'{sd}ForeArm'].matrix.to_3x3()
        rig.pose.bones[f'{sd}Hand'].matrix = Matrix.Translation(p.head(f'{sd}Hand')) @ (fore_now @ fore_was.inverted() @ hand_was).to_4x4()
        update()


def osei(p, human):
    """At his console in the tower (Constant Bearing): the film's rig at 64.6 s, seated, palms on the desk strip, the head down to the display. Fingers relaxed over it."""
    from_rig(p, human, 'osei')
    for sd in ('Left', 'Right'):
        p.fingers(sd, 18, thumb=(8, 10))


def marchetti(p, human):
    """The tower supervisor braced at the console: the film's rig at 80.6 s, one palm on his panel, the other on the rail."""
    from_rig(p, human, 'marchetti')
    for sd in ('Left', 'Right'):
        p.fingers(sd, 14, thumb=(10, 8))


def tower_watch(p, human):
    """The third controller at her own console, seated like Osei: the film's rig at 64.6 s."""
    from_rig(p, human, 'tower-watch')
    for sd in ('Left', 'Right'):
        p.fingers(sd, 18, thumb=(8, 10))


# The pedal glider's seat: the crank axle this far ahead of the hip joint centre and above it, the ankle behind and above the pedal
# spindle with the ball of the foot on it, and the side grips beside the hips. src/glider-view.ts uses the same numbers, from the figure's own hips, to place the crank.
PEDAL_BB = (0.0, -0.63, 0.10)
PEDAL_ANKLE = (0.115, 0.10, 0.06)
PEDAL_GRIP = (0.25, -0.04, 0.12)


def pedal_pilot(p, human):
    """The pedal glider's pilot: reclined 30 degrees on the sling, both feet at the crank axle (the middle of the stroke, so the skin deforms least as the
    runtime turns the legs round the crank), hands closed on the two side grips by her hips, the head brought up to look ahead over her knees."""
    p.turn('Hips', (1, 0, 0), -30)
    p.turn('Spine1', (1, 0, 0), 5)
    p.turn('Spine2', (1, 0, 0), 6)
    p.turn('Neck', (1, 0, 0), 9)
    p.turn('Head', (1, 0, 0), 12)
    hip = (p.head('LeftUpLeg') + p.head('RightUpLeg')) / 2
    bb = hip + Vector(PEDAL_BB)
    for sd, sx in (('Left', 1), ('Right', -1)):
        ankle = bb + Vector((sx * PEDAL_ANKLE[0], PEDAL_ANKLE[1], PEDAL_ANKLE[2]))
        p.limb(f'{sd}UpLeg', f'{sd}Leg', f'{sd}Foot', ankle, (sx * 0.08, -0.35, 1))
        p.aim(f'{sd}Foot', f'{sd}ToeBase', (sx * 0.05, -1, -0.45))
    for sd, sx in (('Left', 1), ('Right', -1)):
        grip = hip + Vector((sx * PEDAL_GRIP[0], PEDAL_GRIP[1], PEDAL_GRIP[2]))
        p.limb(f'{sd}Arm', f'{sd}ForeArm', f'{sd}Hand', grip, (sx * 1, 0.5, -0.1))
        p.aim(f'{sd}Hand', f'{sd}HandMiddle1', (sx * 0.1, -1, -0.35))
        p.fingers(sd, 52, thumb=(18, 24))
    print('[pedal-pilot] hip', tuple(round(v, 4) for v in hip), 'head', tuple(round(v, 4) for v in p.head('Head')))


def sailor(p, human):
    """The sailboat's helmsman, seated at the deck edge facing the bow: thighs forward and a little down, shins down to the cockpit floor, torso upright,
    hands forward at the hips closed on a line. The runtime moves him across the boat, rolls him out as he hikes and solves legs and arms onto
    the straps, the tiller extension and the sheet each frame, so this is the middle of what the skin does."""
    hip = (p.head('LeftUpLeg') + p.head('RightUpLeg')) / 2
    p.turn('Spine1', (1, 0, 0), -3)
    p.turn('Spine2', (1, 0, 0), -3)
    for sd, sx in (('Left', 1), ('Right', -1)):
        ankle = hip + Vector((sx * 0.12, -0.62, -0.40))
        p.limb(f'{sd}UpLeg', f'{sd}Leg', f'{sd}Foot', ankle, (sx * 0.05, -0.2, 1))
        p.aim(f'{sd}Foot', f'{sd}ToeBase', (sx * 0.05, -1, -0.35))
    for sd, sx in (('Left', 1), ('Right', -1)):
        hand = hip + Vector((sx * 0.20, -0.42, 0.26))
        p.limb(f'{sd}Arm', f'{sd}ForeArm', f'{sd}Hand', hand, (sx * 1, 0.4, -0.4))
        p.aim(f'{sd}Hand', f'{sd}HandMiddle1', (sx * 0.1, -1, -0.25))
        p.fingers(sd, 50, thumb=(18, 24))
    print('[sailor] hip', tuple(round(v, 4) for v in hip), 'head', tuple(round(v, 4) for v in p.head('Head')))


# The hot-air balloon's basket: both crew stand on the floor (figure z = 0 is the basket floor) facing a rail whose padded top is
# RAIL_Z high and whose middle is RAIL_Y in front of the figure's origin (-y is forward). The pilot's right hand rests on the rail near the blast valve and the runtime
# raises it to the valve's handle (VALVE) when the burner fires; src/balloon-crew.ts uses the same numbers. Both bodies stay close to their own rest stance.
BALLOON_RAIL = (-0.345, 1.08)
BALLOON_VALVE = (-0.44, -0.22, 1.30)


def balloon_rail_hand(p, sd, x, lean_pole=0.55):
    """The wrist `x` across and over the rail, the elbow down and out, the fingers over the pad."""
    sx = 1 if sd == 'Left' else -1
    p.limb(f'{sd}Arm', f'{sd}ForeArm', f'{sd}Hand', (x, BALLOON_RAIL[0] + 0.085, BALLOON_RAIL[1] + 0.065), (sx * 0.9, 0.55, -0.7))
    p.aim(f'{sd}Hand', f'{sd}HandMiddle1', (sx * 0.05, -1, -0.30))
    p.fingers(sd, 26, thumb=(10, 12))


def balloon_pilot(p, human):
    """The pilot at the rail by the burner frame: a little forward over it, weight easy on both feet, the left hand flat on the rail, the right resting beside the blast
    valve's corner post (the runtime lifts it onto the valve), the head up and a little to the right as he reads the envelope."""
    p.turn('Hips', (0, 0, 1), -3.0)
    p.turn('Spine1', (1, 0, 0), 5)
    p.turn('Spine2', (1, 0, 0), 4)
    p.turn('Spine2', (0, 1, 0), -3)
    p.turn('LeftShoulder', (0, 1, 0), 3)
    p.turn('RightShoulder', (0, 1, 0), -3)
    balloon_rail_hand(p, 'Left', 0.25)
    balloon_rail_hand(p, 'Right', -0.27)
    p.turn('Neck', (1, 0, 0), -4)
    p.turn('Head', (1, 0, 0), -7)
    p.turn('Head', (0, 0, 1), -9)
    print('[balloon-pilot] shoulder', tuple(round(v, 3) for v in p.head('RightArm')), 'wrist', tuple(round(v, 3) for v in p.head('RightHand')))


def balloon_guest(p, human):
    """The passenger at the opposite rail: both forearms on it, leaning out a little over the top, the head turned to the view on her left."""
    p.turn('Spine1', (1, 0, 0), 7)
    p.turn('Spine2', (1, 0, 0), 5)
    p.turn('Spine2', (0, 1, 0), 3)
    balloon_rail_hand(p, 'Left', 0.20)
    balloon_rail_hand(p, 'Right', -0.20)
    p.turn('Neck', (1, 0, 0), -5)
    p.turn('Head', (1, 0, 0), -6)
    p.turn('Head', (0, 0, 1), 16)
    p.turn('Head', (0, 1, 0), 3)
    print('[balloon-guest] shoulder', tuple(round(v, 3) for v in p.head('RightArm')), 'wrist', tuple(round(v, 3) for v in p.head('RightHand')))


def carried(cid, curl=16, thumb=(8, 10)):
    """A person a resident rig drives aboard the shuttle or the Lantern: bound in the rig's own pose at the instant the scene holds most, fingers relaxed."""
    def pose(p, human):
        from_rig(p, human, cid)
        for sd in ('Left', 'Right'):
            p.fingers(sd, curl, thumb=thumb)
    return pose


def relaxed(p, human):
    """Somebody who stands and waits, for a person without a pose of their own: weight on one leg, the other foot a little out and ahead, both arms hanging with soft elbows,
    the head turned a little towards the free leg. Which leg carries, and by how much each part turns, is drawn from the id."""
    rng = random.Random('relaxed ' + human.id)
    k, m = human.scale, rng.choice((-1, 1))                         # m = 1: the right leg carries
    stand, free = ('Right', 'Left') if m > 0 else ('Left', 'Right')
    near, far = p.head(f'{stand}Foot').copy(), p.head(f'{free}Foot').copy()
    much = rng.uniform(0.75, 1.1)
    p.shift('Hips', (-0.034 * m * much * k, 0.004, -0.010 * k))
    p.turn('Hips', (0, 1, 0), 3.6 * m * much)
    p.turn('Hips', (0, 0, 1), 3.0 * m)
    p.turn('Spine', (0, 1, 0), -3.4 * m * much)
    p.turn('Spine1', (0, 1, 0), -2.6 * m * much)
    p.turn('Spine2', (1, 0, 0), 1.5)
    p.limb(f'{stand}UpLeg', f'{stand}Leg', f'{stand}Foot', (-0.070 * m * k, near.y + 0.012, near.z), (-0.05 * m, -1, 0))
    p.plant(f'{stand}Foot', yaw=-6 * m)
    p.limb(f'{free}UpLeg', f'{free}Leg', f'{free}Foot', (0.115 * m * k, far.y - rng.uniform(0.05, 0.09), far.z), (0.14 * m, -1, 0))
    p.plant(f'{free}Foot', yaw=14 * m)
    for sd, x in (('Left', 1), ('Right', -1)):
        p.aim(f'{sd}Arm', f'{sd}ForeArm', (x * rng.uniform(0.20, 0.26), rng.uniform(0.08, 0.16), -1))
        p.aim(f'{sd}ForeArm', f'{sd}Hand', (x * 0.04, -rng.uniform(0.16, 0.28), -1))
        p.aim(f'{sd}Hand', f'{sd}HandMiddle1', (-x * 0.05, -0.12, -1))
        p.fingers(sd, rng.uniform(13, 19), thumb=(0, 8))
    p.turn('Neck', (0, 0, 1), 3.5 * m)
    p.turn('Head', (0, 0, 1), 5.5 * m)
    p.turn('Head', (0, 1, 0), 2.0 * m)


def fitting(p, human):
    """How clothes are made and tried on: straight, feet a hip apart, arms held away from the body, the way Krea draws a shop mannequin."""
    k = human.scale
    for sd, x in (('Left', 1), ('Right', -1)):
        foot = p.head(f'{sd}Foot').copy()
        p.limb(f'{sd}UpLeg', f'{sd}Leg', f'{sd}Foot', (x * 0.098 * k, foot.y, foot.z), (0.05 * x, -1, 0))
        p.plant(f'{sd}Foot', yaw=x * 8)
        p.aim(f'{sd}Arm', f'{sd}ForeArm', (x * 0.31, 0.03, -1))
        p.aim(f'{sd}ForeArm', f'{sd}Hand', (x * 0.20, -0.14, -1))
        p.aim(f'{sd}Hand', f'{sd}HandMiddle1', (x * 0.06, -0.10, -1))
        p.fingers(sd, 8, thumb=(0, 8))


def beach_guest(p, human):
    """Standing towards whoever looks: weight on the right leg, the hip out over it, and both hands holding the open fronts of the cover-up together at the waist, backs of the hands out."""
    k = human.scale
    near, far = p.head('RightFoot').copy(), p.head('LeftFoot').copy()
    p.shift('Hips', (-0.040 * k, 0.004, -0.011 * k))
    p.turn('Hips', (0, 1, 0), 4.6)
    p.turn('Hips', (0, 0, 1), 3.0)
    p.turn('Spine', (0, 1, 0), -4.4)
    p.turn('Spine1', (0, 1, 0), -3.4)
    p.turn('Spine2', (0, 1, 0), 1.0)
    p.turn('Spine1', (0, 0, 1), -2.0)
    p.limb('RightUpLeg', 'RightLeg', 'RightFoot', (-0.066 * k, near.y + 0.010, near.z), (-0.05, -1, 0))
    p.plant('RightFoot', yaw=-7)
    p.limb('LeftUpLeg', 'LeftLeg', 'LeftFoot', (0.092 * k, far.y - 0.085, far.z), (0.02, -1, 0))
    p.plant('LeftFoot', yaw=13)
    waist = p.head('Hips').lerp(p.head('Spine1'), 0.62)
    for sd, x in (('Left', 1), ('Right', -1)):
        p.limb(f'{sd}Arm', f'{sd}ForeArm', f'{sd}Hand', (waist.x + x * 0.098 * k, waist.y - 0.166 * k, waist.z + 0.052 * k), (x * 1.0, 0.42, -0.62))
        p.aim(f'{sd}Hand', f'{sd}HandMiddle1', (-x * 1.0, -0.10, 0.02))
        p.fingers(sd, 62, thumb=(16, 24))
    p.turn('Neck', (0, 0, 1), -1.5)
    p.turn('Head', (0, 0, 1), -2.5)
    p.turn('Head', (0, 1, 0), 3.0)
    p.turn('Head', (1, 0, 0), -1.0)


CARRIED = ('shuttle-observer', 'shuttle-observer-2', 'shuttle-reader', 'shuttle-glider', 'lantern-medic', 'lantern-suiting', 'lantern-engineer', 'lantern-galley-man', 'lantern-galley-woman')


POSES = {'beach-guest': beach_guest, 'lookout': lookout, 'companion': companion, 'sunbather-knee': reclining, 'osei': osei, 'marchetti': marchetti, 'tower-watch': tower_watch, 'pedal-pilot': pedal_pilot, 'sailor': sailor, 'balloon-pilot': balloon_pilot, 'balloon-guest': balloon_guest}
POSES.update({cid: carried(cid) for cid in CARRIED})
def stride(p, human):
    """A full step, for trying clothes on: the left foot ahead, the right behind, the arms against the legs."""
    k = human.scale
    feet = {sd: p.head(f'{sd}Foot').copy() for sd in ('Left', 'Right')}
    p.shift('Hips', (0, 0, -0.045 * k))
    for sd, x, ahead in (('Left', 1, -0.36), ('Right', -1, 0.34)):
        f = feet[sd]
        p.limb(f'{sd}UpLeg', f'{sd}Leg', f'{sd}Foot', (x * 0.09 * k, f.y + ahead * k, f.z + (0.03 if ahead > 0 else 0.0)), (0.03 * x, -1, 0))
        p.plant(f'{sd}Foot', yaw=x * 5)
        swing = 0.42 if sd == 'Right' else -0.32
        p.aim(f'{sd}Arm', f'{sd}ForeArm', (x * 0.20, -swing, -1))
        p.aim(f'{sd}ForeArm', f'{sd}Hand', (x * 0.06, -swing - 0.25, -1))
        p.fingers(sd, 14, thumb=(0, 8))


def seated(p, human):
    """On a seat of 46 cm, hands on the thighs."""
    k = human.scale
    feet = {sd: p.head(f'{sd}Foot').copy() for sd in ('Left', 'Right')}
    hips = p.head('Hips').copy()
    p.shift('Hips', (0, 0.02, 0.56 * k - hips.z))
    for sd, x in (('Left', 1), ('Right', -1)):
        f = feet[sd]
        p.limb(f'{sd}UpLeg', f'{sd}Leg', f'{sd}Foot', (x * 0.11 * k, f.y - 0.40 * k, f.z), (0.08 * x, -1, 0.35))
        p.plant(f'{sd}Foot', yaw=x * 7)
        p.aim(f'{sd}Arm', f'{sd}ForeArm', (x * 0.22, 0.02, -1))
        p.aim(f'{sd}ForeArm', f'{sd}Hand', (-x * 0.08, -1, -0.28))
        p.fingers(sd, 10, thumb=(0, 8))


def reach(p, human):
    """Both hands up, as for a strap."""
    fitting(p, human)
    for sd, x in (('Left', 1), ('Right', -1)):
        p.aim(f'{sd}Arm', f'{sd}ForeArm', (x * 0.45, -0.25, 0.85))
        p.aim(f'{sd}ForeArm', f'{sd}Hand', (x * 0.02, -0.30, 1))
        p.aim(f'{sd}Hand', f'{sd}HandMiddle1', (0, -0.15, 1))


def open_stance(p, human):
    """For somebody who runs and swims: the middle of what the joints do. Upper arms 45 degrees off the sides, so that neither a hanging arm nor
    one stretched overhead is far away; feet well apart, so that no thigh takes its cloth or light from the other; elbows and knees soft, the head level."""
    k = human.scale
    for sd, x in (('Left', 1), ('Right', -1)):
        foot = p.head(f'{sd}Foot').copy()
        p.limb(f'{sd}UpLeg', f'{sd}Leg', f'{sd}Foot', (x * 0.185 * k, foot.y, foot.z + 0.004), (0.06 * x, -1, 0))
        p.plant(f'{sd}Foot', yaw=x * 6)
        p.aim(f'{sd}Arm', f'{sd}ForeArm', (x * 1.0, 0.02, -1))
        p.aim(f'{sd}ForeArm', f'{sd}Hand', (x * 0.80, -0.22, -1))
        p.aim(f'{sd}Hand', f'{sd}HandMiddle1', (x * 0.72, -0.20, -1))
        p.fingers(sd, 9, thumb=(0, 6))


# Poses anybody can take: a character names one in its entry (`"pose": "relaxed"`) instead of having a function here.
SHARED = {'relaxed': relaxed, 'stride': stride, 'seated': seated, 'reach': reach, 'open': open_stance}

# Review stills per character for --look: (views, resolution, samples) of human_lib.preview.
VIEWS = {
    'lookout': ([('front', (0, -5.5, 1.1), (0, 0, 0.93), 95), ('head', (0.45, -1.1, 1.74), (0.0, -0.04, 1.69), 110), ('eye', (0.28, -0.5, 1.74), (0.02, -0.1, 1.715), 120),
                 ('waist', (0.35, -1.6, 1.0), (-0.04, -0.1, 0.93), 110), ('hem', (1.0, -1.9, 0.7), (0.05, 0, 0.75), 90)], (700, 900), 48),
    'sunbather-knee': ([('side', (3.6, -1.6, 1.2), (0, -0.05, 0.25), 60), ('top', (0.4, -2.2, 2.9), (0, -0.05, 0.2), 60)], (1100, 750), 24),
    'companion': ([('front', (0, -5.2, 1.0), (0, 0, 0.85), 95)], (700, 900), 24),
    'osei': ([('side', (3.4, -1.2, 1.0), (0, -0.2, 0.75), 70), ('front', (0.6, -3.2, 1.2), (0, -0.2, 0.8), 70), ('back', (-0.9, 2.6, 1.4), (0, -0.2, 0.85), 70)], (800, 800), 24),
    'tower-watch': ([('side', (3.4, -1.2, 1.0), (0, -0.2, 0.75), 70), ('back', (-0.9, 2.6, 1.4), (0, -0.2, 0.85), 70)], (800, 800), 24),
    'balloon-pilot': ([('front', (0.8, -4.2, 1.2), (0, 0, 0.95), 85), ('side', (3.6, -0.8, 1.1), (0, 0, 0.95), 85)], (700, 900), 24),
    'balloon-guest': ([('front', (0.8, -4.2, 1.2), (0, 0, 0.95), 85), ('side', (3.6, -0.8, 1.1), (0, 0, 0.95), 85)], (700, 900), 24),
    'marchetti': ([('front', (0.8, -4.2, 1.2), (0, 0, 0.95), 85), ('side', (3.6, -0.8, 1.1), (0, 0, 0.95), 85)], (700, 900), 24),
}

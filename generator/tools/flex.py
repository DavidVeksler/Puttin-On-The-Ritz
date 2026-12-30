"""Corrective shapes for people who swim and run: what a shoulder and a hip look like far from the pose the model ships in.

  python tools/flex.py <id> [<id> ...] [--report]
A point that follows two bones at once is drawn towards the joint when they turn far against each other: with an arm overhead the shoulder folds in and a strap stands off it. For an arm
held to the side, to the front and overhead, and a thigh raised to the front, this works out the shape the whole skin should have (dual quaternions, which keep the volume, less of them overhead, then relaxed round the joint with the body's own
detail put back), carries the clothes with it, and writes what the model has to add in its shipped pose so that plain skinning arrives there. pack.mjs adds the shapes
to the near and middle level; the renderer (src/humans/flex.ts of the show) turns them on by where the limb points. Reads <id>.glb and <id>-collider.npz of stage 3, writes <id>-flex.json and .bin beside them. About 40 s a person.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree

WORK = Path(__file__).resolve().parents[1] / 'cache' / 'humans'
# Examples of a limb, by the way it points in the figure's axes (the left one; x is mirrored for the right). Their shares at any other direction: src/humans/flex.ts, the same numbers.
EXAMPLES = {'arm': {'Hang': (0.12, -1, 0.05), 'Low': (0.15, -0.72, 0.68), 'Side': (1, 0.05, 0.05), 'Front': (0.18, -0.10, 1), 'High': (0.42, 0.76, 0.66), 'Up': (0.10, 1, 0.05)}, 'thigh': {'Half': (0.14, -0.55, 0.83), 'High': (0.14, 0.28, 0.96)}}
WIDTH = {'arm': 40.0, 'thigh': 45.0}          # degrees: how far an example reaches
JOINT = {'arm': ('Arm', 'ForeArm', 0.15), 'thigh': ('UpLeg', 'Leg', 0.17)}
SHAPES = [f'{limb}{name}{side[0]}' for limb, names in EXAMPLES.items() for name in names for side in ('Left', 'Right')]
EVEN = 0.010                                  # metres
LEVELS = ('skin_lod0', 'skin_lod1', 'cloth_lod0', 'cloth_lod1')


def read(path):
    data = path.read_bytes()
    n = struct.unpack('<I', data[12:16])[0]
    j, blob = json.loads(data[20:20 + n]), data[28 + n:]
    kinds, sizes = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}, {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}

    def values(i):
        a = j['accessors'][i]
        view = j['bufferViews'][a['bufferView']]
        x = np.frombuffer(blob, kinds[a['componentType']], a['count'] * sizes[a['type']], view.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, sizes[a['type']])
        return x.astype(float) / np.iinfo(x.dtype).max if a.get('normalized') else x
    return j, values


def rotation(axis, degrees):
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(degrees)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def quaternion(r):
    """Of a rotation matrix, (w, x, y, z)."""
    q = np.sqrt(np.maximum(0, [1 + r[0, 0] + r[1, 1] + r[2, 2], 1 + r[0, 0] - r[1, 1] - r[2, 2], 1 - r[0, 0] + r[1, 1] - r[2, 2], 1 - r[0, 0] - r[1, 1] + r[2, 2]])) / 2
    q[1:] = np.copysign(q[1:], [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return q / np.linalg.norm(q)


def times(a, b):
    w, x, y, z = np.moveaxis(a, -1, 0)
    s, i, j, k = np.moveaxis(b, -1, 0)
    return np.stack([w * s - x * i - y * j - z * k, w * i + x * s + y * k - z * j, w * j - x * k + y * s + z * i, w * k + x * j - y * i + z * s], -1)


def matrices(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1), np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


class Rig:
    def __init__(self, j):
        nodes = j['nodes']
        self.parent = {c: i for i, n in enumerate(nodes) for c in n.get('children', [])}
        self.joints = j['skins'][0]['joints']
        self.names = [nodes[i]['name'] for i in self.joints]
        self.nodes = nodes

    def place(self, i):
        n = self.nodes[i]
        x, y, z, w = n.get('rotation', (0, 0, 0, 1))
        m = np.eye(4)
        m[:3, :3] = matrices(np.array([w, x, y, z])) * np.array(n.get('scale', (1, 1, 1)))
        m[:3, 3] = n.get('translation', (0, 0, 0))
        return self.place(self.parent[i]) @ m if i in self.parent else m

    def moved(self, turns, share=1.0):
        """Per joint, what takes a point of the shipped pose to the bent one."""
        at = {n: self.place(i)[:3, 3] for n, i in zip(self.names, self.joints)}
        out = {n: np.eye(4) for n in self.names}
        below = {n: self.nodes[i] for n, i in zip(self.names, self.joints)}

        def under(name):
            for c in below[name].get('children', []):
                if self.nodes[c]['name'] in out:
                    yield self.nodes[c]['name']
                    yield from under(self.nodes[c]['name'])
        for name, axis, degrees in turns:
            r, about = rotation(axis, degrees * share), (out[name] @ np.r_[at[name], 1])[:3]
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = r, about - r @ about
            for n in (name, *under(name)):
                out[n] = m @ out[n]
        return np.array([out[n] for n in self.names])


def linear(co, at, w, bones):
    m = (bones[at] * w[..., None, None]).sum(1)
    return np.einsum('nij,nj->ni', m[:, :3, :3], co) + m[:, :3, 3], m[:, :3, :3]


def dual(co, at, w, bones):
    """Dual quaternion skinning: positions and rotations."""
    real = np.array([quaternion(m[:3, :3]) for m in bones])
    part = 0.5 * times(np.c_[np.zeros(len(bones)), bones[:, :3, 3]], real)
    first = np.take_along_axis(at, w.argmax(1)[:, None], 1)[:, 0]
    sign = np.where((real[at] * real[first][:, None]).sum(-1) < 0, -1, 1) * w
    q, d = (real[at] * sign[..., None]).sum(1), (part[at] * sign[..., None]).sum(1)
    size = np.linalg.norm(q, axis=1, keepdims=True)
    q, d = q / size, d / size
    move = 2 * times(d, q * [1, -1, -1, -1])[:, 1:]
    r = matrices(q)
    return np.einsum('nij,nj->ni', r, co) + move, r


def normals(co, tri):
    n = np.zeros_like(co)
    f = np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]])
    for k in range(3):
        np.add.at(n, tri[:, k], f)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


class Skin:
    """The whole body under the clothes, and the shape it should have in a bend."""

    def __init__(self, cid, rig):
        c = np.load(WORK / f'{cid}-collider.npz')
        self.co, self.tri = c['co'].astype(float), c['tri']
        order = np.array([rig.names.index(str(b)) for b in c['bones']])
        self.at, self.w = order[c['at']], c['weight'].astype(float)
        e = np.unique(np.sort(np.r_[self.tri[:, [0, 1]], self.tri[:, [1, 2]], self.tri[:, [2, 0]]], 1), axis=0)
        near = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(self.co),) * 2).tocsr()
        self.mean = diags(1 / np.maximum(near.sum(1).A1 if hasattr(near.sum(1), 'A1') else np.asarray(near.sum(1)).ravel(), 1)) @ near
        self.normal = normals(self.co, self.tri)
        self.tree = cKDTree(self.co)

    def soft(self, co, zone, rounds=36):
        for _ in range(rounds):
            co = co + (self.mean @ co - co) * 0.6 * zone
        return co

    def bent(self, bones, joint, radius, way):
        co, turn = dual(self.co, self.at, self.w, bones)
        # Past the horizontal dual quaternions swell: the flank would stand out farther than the raised arm. The higher the limb, the more of plain skinning's narrower shape.
        co += 0.65 * max(0.0, unit(way)[1]) * (linear(self.co, self.at, self.w, bones)[0] - co)
        zone = np.exp(-((np.linalg.norm(self.co - joint, axis=1) / radius) ** 4))[:, None]
        detail = self.co - self.soft(self.co, zone)
        return self.soft(co, zone) + np.einsum('nij,nj->ni', turn, detail), turn


def carry(skin, co, n, want, turn, even=0.0):
    """Points and directions of a mesh that lies on the skin, where the skin has the shape `want`. `even` (metres), for clothes: from all the skin about as near, so that neither its detail nor its grid shows in them."""
    d, i = skin.tree.query(co, k=48 if even else 6)
    w = np.exp((d[:, :1] ** 2 - d * d) / (2 * even * even)) if even else 1 / (d * d + 1e-9)
    w /= w.sum(1, keepdims=True)
    off = np.einsum('nkij,nkj->nki', turn[i], co[:, None] - skin.co[i])
    place = ((want[i] + off) * w[..., None]).sum(1)
    # a direction turns with the skin, and then by what the relaxed shape leans away from that
    now = normals(want, skin.tri)
    was = np.einsum('nij,nj->ni', turn, skin.normal)
    lean = ((now - was)[i] * w[..., None]).sum(1)
    way = (np.einsum('nkij,nj->nki', turn[i], n) * w[..., None]).sum(1) + lean
    return place, way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)


def added(place, way, co, n, at, w, bones, floor=0.3, most=0.07):
    """What the shipped pose needs so that linear skinning puts the points at `place`, facing `way`."""
    m = (bones[at] * w[..., None, None]).sum(1)
    u, s, v = np.linalg.svd(m[:, :3, :3])
    back = np.einsum('nji,nj,nkj->nik', v, 1 / np.maximum(s, floor), u)
    move = np.einsum('nij,nj->ni', back, place - (np.einsum('nij,nj->ni', m[:, :3, :3], co) + m[:, :3, 3]))
    size = np.linalg.norm(move, axis=1, keepdims=True)
    move *= np.minimum(1, most / np.maximum(size, 1e-9))
    move *= np.clip((size - 0.0002) / 0.001, 0, 1)
    lean = np.einsum('nij,nj->ni', back, way)
    lean = lean / np.maximum(np.linalg.norm(lean, axis=1, keepdims=True), 1e-9) - n
    # only where the shape moves the surface, or near it
    return move, lean * np.clip(size / 0.004, 0, 1)


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def between(a, b):
    return np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1)))


def reached(limb, side, start, way):
    """Turns that point a limb `way` by the shortest path from the shipped pose; above the chest the collar bone goes with the arm."""
    axis, whole = np.cross(start, way), between(start, way)
    if whole < 0.1:
        return ()
    lift = 0 if limb != 'arm' else min(whole, 24 * np.clip((between((0, -1, 0), way) - 70) / 105, 0, 1))
    return (*(((f'{side}Shoulder', axis, lift),) if lift > 0.5 else ()), (side + JOINT[limb][0], axis, whole - lift))


def shares(limb, start, ways, way):
    """How much of each example a direction gets: radial functions through the examples and the shipped pose, where all are nothing."""
    centres = [start, *ways]
    bell = lambda a, b: np.exp(-(between(a, b) / WIDTH[limb]) ** 2)
    fit = np.linalg.inv([[bell(a, b) for b in centres] for a in centres])
    return np.clip(np.array([bell(way, c) for c in centres]) @ fit, 0, 1)[1:]


def main():
    report, ids = '--report' in sys.argv, [a for a in sys.argv[1:] if not a.startswith('--')]
    for cid in ids:
        j, values = read(WORK / f'{cid}.glb')
        rig = Rig(j)
        skin, book, blob = Skin(cid, rig), [], []
        parts, done = {}, {}
        spot = lambda bone: rig.place(rig.joints[rig.names.index(bone)])[:3, 3]
        for name in LEVELS:
            p = next(m for m in j['meshes'] if m['name'] == name)['primitives'][0]['attributes']
            w = values(p['WEIGHTS_0']).astype(float)
            parts[name] = [values(p[k]).astype(float) for k in ('POSITION', 'NORMAL')] + [values(p['JOINTS_0']).astype(int), w / np.maximum(w.sum(1, keepdims=True), 1e-9)]
            book.append({'name': name, 'count': len(w), 'shapes': SHAPES})
        for limb, examples in EXAMPLES.items():
            for side, x in (('Left', 1), ('Right', -1)):
                bone, end, radius = JOINT[limb]
                at = spot(side + bone)
                start, ways = unit(spot(side + end) - at), [unit((v[0] * x, *v[1:])) for v in examples.values()]
                for name_, way in zip(examples, ways):
                    bones = rig.moved(reached(limb, side, start, way))
                    want, turn = skin.bent(bones, at, radius, way)
                    for name, (co, n, joint, w) in parts.items():
                        done[name, f'{limb}{name_}{side[0]}'] = added(*carry(skin, co, n, want, turn, EVEN if name.startswith('cloth') else 0), co, n, joint, w, bones)
                if not report or side == 'Right':
                    continue
                for path in ('front', 'side') if limb == 'arm' else ('front',):
                    for e in (0, 20, 40, 60, 90, 120, 150, 175) if limb == 'arm' else (30, 60, 90, 110):
                        a = np.radians(e)
                        way = unit((np.sin(a), -np.cos(a), 0) if path == 'side' else (0.12, -np.cos(a), np.sin(a)))
                        half, k = rig.moved(reached(limb, side, start, way)), shares(limb, start, ways, way)
                        right, r = skin.bent(half, at, radius, way)
                        said = []
                        for name in ('skin_lod0', 'cloth_lod0'):
                            co, n, joint, w = parts[name]
                            near = np.linalg.norm(co - at, axis=1) < radius
                            if not near.any():
                                continue
                            goal = carry(skin, co, n, right, r)[0]
                            move = sum(done[name, f'{limb}{e_}L'][0] * q for e_, q in zip(examples, k))
                            off = [np.percentile(np.linalg.norm(linear(co + m, joint, w, half)[0] - goal, axis=1)[near], 95) * 1000 for m in (0, move)]
                            said.append(f'{name[:-5]} {off[0]:.1f} -> {off[1]:.1f} mm')
                        print(f'  {cid} {limb} {path} {e} deg, shares {k.round(2)}, 95%: ' + ', '.join(said))
        for name in LEVELS:
            for shape in SHAPES:
                blob += [np.asarray(x, '<f4') for x in done[name, shape]]
        (WORK / f'{cid}-flex.bin').write_bytes(b''.join(x.tobytes() for x in blob))
        (WORK / f'{cid}-flex.json').write_text(json.dumps({'meshes': book}), encoding='utf-8')
        print(f'{cid}: ' + ', '.join(f'{s} up to {max(np.linalg.norm(done[n, s][0], axis=1).max() for n in LEVELS) * 1000:.0f} mm' for s in SHAPES))


if __name__ == '__main__':
    main()

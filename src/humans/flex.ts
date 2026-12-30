/**
 * Corrective shapes of people who run and swim (scripts/assets/humans/flex.py): plain skinning folds a shoulder in when the arm goes overhead, and a hip when the thigh comes up.
 * A model that has the shapes gets each by where the limb points, seen from the chest or the pelvis: radial functions through the examples, nothing in the shipped pose.
 * A pure function of the posed bones. Models without the shapes are left alone.
 */
import * as THREE from 'three';

// The way each example points (the left limb; x is mirrored for the right) and how far it reaches, in degrees. The same numbers as EXAMPLES and WIDTH in flex.py.
const LIMBS = [
  { limb: 'arm', from: 'Arm', to: 'ForeArm', on: 'Spine2', width: 40, examples: { Hang: [0.12, -1, 0.05], Low: [0.15, -0.72, 0.68], Side: [1, 0.05, 0.05], Front: [0.18, -0.10, 1], High: [0.42, 0.76, 0.66], Up: [0.10, 1, 0.05] } },
  { limb: 'thigh', from: 'UpLeg', to: 'Leg', on: 'Hips', width: 45, examples: { Half: [0.14, -0.55, 0.83], High: [0.14, 0.28, 0.96] } }
] as const;

type Bones = ReadonlyMap<string, THREE.Bone>;
interface Limb { from: THREE.Bone; to: THREE.Bone; on: THREE.Bone; /** The chest's or pelvis's own axes back to the figure's, as shipped. */ back: THREE.Quaternion; width: number; names: string[]; centres: THREE.Vector3[]; fit: number[][] }

const A = new THREE.Vector3(), B = new THREE.Vector3(), Q = new THREE.Quaternion();
const bell = (a: THREE.Vector3, b: THREE.Vector3, width: number): number => Math.exp(-((Math.acos(Math.min(1, Math.max(-1, a.dot(b)))) * THREE.MathUtils.RAD2DEG / width) ** 2));

function inverse(m: number[][]): number[][] {
  const n = m.length, a = m.map((row, i) => [...row, ...row.map((_, k) => +(i === k))]);
  for (let i = 0; i < n; i++) {
    const p = a[i][i];                                   // positive definite: no pivoting
    for (let k = 0; k < 2 * n; k++) a[i][k] /= p;
    for (let j = 0; j < n; j++) if (j !== i) { const f = a[j][i]; for (let k = 0; k < 2 * n; k++) a[j][k] -= f * a[i][k]; }
  }
  return a.map(row => row.slice(n));
}

export class Flex {
  private readonly limbs: Limb[] = [];
  private readonly shares: Record<string, number> = {};

  /** Bones in the shipped pose, with their world matrices up to date. */
  constructor(bones: Bones) {
    for (const { limb, from, to, on, width, examples } of LIMBS) for (const side of ['Left', 'Right']) {
      const a = bones.get(side + from), b = bones.get(side + to), c = bones.get(on), x = side === 'Left' ? 1 : -1;
      if (!a || !b || !c) continue;
      const back = c.getWorldQuaternion(new THREE.Quaternion());
      const start = b.getWorldPosition(new THREE.Vector3()).sub(a.getWorldPosition(A)).normalize();
      const centres = [start, ...Object.values(examples).map(v => new THREE.Vector3(v[0] * x, v[1], v[2]).normalize())];
      this.limbs.push({ from: a, to: b, on: c, back, width, centres, names: Object.keys(examples).map(name => `${limb}${name}${side[0]}`), fit: inverse(centres.map(p => centres.map(q => bell(p, q, width)))) });
    }
  }

  /** Reads the posed bones; their world matrices must be up to date. */
  read(): Readonly<Record<string, number>> {
    for (const { from, to, on, back, width, names, centres, fit } of this.limbs) {
      const way = to.getWorldPosition(B).sub(from.getWorldPosition(A)).normalize().applyQuaternion(on.getWorldQuaternion(Q).invert()).applyQuaternion(back);
      const near = centres.map(c => bell(way, c, width));
      names.forEach((name, i) => { this.shares[name] = Math.min(1, Math.max(0, near.reduce((sum, v, k) => sum + v * fit[k][i + 1], 0))); });
    }
    return this.shares;
  }
}
/** Whether a model ships the shapes. */
export const flexes = (names: Record<string, number> | undefined): boolean => names?.armHangL !== undefined;

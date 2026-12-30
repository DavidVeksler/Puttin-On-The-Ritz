/** Where the fitted head of the pictures is on the posed figure: the eyes say it, so no number is set by hand. */
import * as THREE from 'three';
import type { HeroHuman } from '../baseline/src/humans/hero';

/** Least-squares sphere through the front of an eyeball. */
function ball(all: THREE.Vector3[]): THREE.Vector3 {
  // About their own middle and in centimetres: a sphere of 11 mm seen from 1.5 m away has no centre a double can find.
  const mean = all.reduce((s, p) => s.add(p), new THREE.Vector3()).divideScalar(all.length), points = all.map(p => p.clone().sub(mean).multiplyScalar(100));
  const m = Array.from({ length: 4 }, () => [0, 0, 0, 0, 0]);
  for (const p of points) { const r = [2 * p.x, 2 * p.y, 2 * p.z, 1], b = p.lengthSq(); for (let i = 0; i < 4; i++) { for (let k = 0; k < 4; k++) m[i][k] += r[i] * r[k]; m[i][4] += r[i] * b; } }
  for (let i = 0; i < 4; i++) { let p = i; for (let k = i + 1; k < 4; k++) if (Math.abs(m[k][i]) > Math.abs(m[p][i])) p = k; [m[i], m[p]] = [m[p], m[i]]; for (let k = 0; k < 4; k++) if (k !== i) { const f = m[k][i] / m[i][i]; for (let j = i; j < 5; j++) m[k][j] -= f * m[i][j]; } }
  return new THREE.Vector3(m[0][4] / m[0][0], m[1][4] / m[1][1], m[2][4] / m[2][2]).divideScalar(100).add(mean);
}
export interface HeadPlace { middle: THREE.Vector3; turn: THREE.Matrix3; scale: number; eyes: [THREE.Vector3, THREE.Vector3] }
export function headPlace(human: HeroHuman, sourceEyes: number[][]): HeadPlace {
  const g = human.meshes.find(m => m.part === 'eyes' && m.level === 0)!.mesh.geometry, p = g.attributes.position, uv = g.attributes.uv, sides: THREE.Vector3[][] = [[], []];
  // The left eye's seam is stored a hair past 0.5, with the right eye's: neither counts.
  for (let i = 0; i < p.count; i++) if (Math.abs(uv.getX(i) - 0.5) > 1e-3) sides[uv.getX(i) < 0.5 ? 0 : 1].push(new THREE.Vector3().fromBufferAttribute(p, i));
  const eyes = sides.map(ball) as [THREE.Vector3, THREE.Vector3], frame = (human.materials.eyes.userData.uniforms as { uEyeFrame: { value: THREE.Matrix3 } }).uEyeFrame.value.clone();
  const apart = Math.hypot(...[0, 1, 2].map(k => sourceEyes[0][k] - sourceEyes[1][k]));
  return { middle: eyes[0].clone().add(eyes[1]).multiplyScalar(0.5), turn: frame, scale: eyes[0].distanceTo(eyes[1]) / apart, eyes };
}
/** A direction of the pictures' space (x to the person's left, -y ahead, z up) on the figure. */
export const turned = (h: HeadPlace, d: number[]): THREE.Vector3 => new THREE.Vector3(d[0], d[2], -d[1]).applyMatrix3(h.turn);
export const placed = (h: HeadPlace, p: number[], origin: number[]): THREE.Vector3 => turned(h, p.map((x, k) => x - origin[k])).multiplyScalar(h.scale).add(h.middle);

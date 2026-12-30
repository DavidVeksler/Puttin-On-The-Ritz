/** The eyes as the picture's camera sees them: which pixels show the ball between the lids, and where on the ball its edge lies. */
import * as THREE from 'three';
import type { HeroHuman } from '../baseline/src/humans/hero';
import type { HeadPlace } from './place';
import type { Look, Seen } from './eyes';

const N = 1024;
export function seen(renderer: THREE.WebGLRenderer, human: HeroHuman, place: HeadPlace, from: THREE.Vector3): Look {
  const target = new THREE.WebGLRenderTarget(N, N), scene = new THREE.Scene(), ball = new THREE.MeshBasicMaterial({ color: 0xffffff }), rest = new THREE.MeshBasicMaterial({ color: 0x000000 }), apart = place.eyes[0].distanceTo(place.eyes[1]); // design-ok: a mask
  const camera = new THREE.PerspectiveCamera(2 * Math.atan(apart * 0.95 / from.distanceTo(place.middle)) * 180 / Math.PI, 1, 0.05, 10), pixels = new Uint8Array(N * N * 4), ray = new THREE.Raycaster();
  camera.position.copy(from); camera.up.set(0, 1, 0).applyMatrix3(place.turn); camera.lookAt(place.middle); camera.updateMatrixWorld(true);
  const g = human.meshes.find(m => m.part === 'eyes' && m.level === 0)!.mesh.geometry, p = g.attributes.position, uv = g.attributes.uv, P = new THREE.Vector3(); let sum = 0, n = 0;
  for (let i = 0; i < p.count; i++) if (Math.abs(uv.getX(i) - 0.5) > 1e-3) { sum += P.fromBufferAttribute(p, i).distanceTo(place.eyes[uv.getX(i) < 0.5 ? 0 : 1]); n++; }
  const radius = sum / n;
  return (): Seen => {
    const parent = human.group.parent, shown = human.meshes.map(m => [m.mesh, m.mesh.visible, m.mesh.material] as const), visible = human.group.visible, tone = renderer.toneMapping;
    human.group.visible = true; scene.add(human.group);
    for (const m of human.meshes) { m.mesh.visible = m.level === 0 && (m.part === 'eyes' || m.part === 'skin'); m.mesh.material = m.part === 'eyes' ? ball : rest; }
    renderer.toneMapping = THREE.NoToneMapping; renderer.setRenderTarget(target); renderer.clear(); renderer.render(scene, camera); renderer.readRenderTargetPixels(target, 0, 0, N, N, pixels); renderer.setRenderTarget(null); renderer.toneMapping = tone;
    for (const [mesh, on, material] of shown) { mesh.visible = on; mesh.material = material; }
    scene.remove(human.group); parent?.add(human.group); human.group.visible = visible;
    const lines = [0, 1].map(side => {
      const c = place.eyes[side].clone().project(camera), left = c.x < 0 ? 0 : N / 2, sphere = new THREE.Sphere(place.eyes[side], radius), upper: THREE.Vector3[] = [], lower: THREE.Vector3[] = []; let area = 0, wide = 0;
      const on = (x: number, y: number): THREE.Vector3 | null => { ray.setFromCamera(new THREE.Vector2((x + 0.5) / N * 2 - 1, (y + 0.5) / N * 2 - 1), camera); return ray.ray.intersectSphere(sphere, new THREE.Vector3()); };
      for (let x = left; x < left + N / 2; x++) {
        // the longest run of ball in the column: a speck beside it is a gap in the corner, not the eye
        let run = 0, best = 0, end = 0; for (let y = 0; y <= N; y++) { if (y < N && pixels[(y * N + x) * 4] > 127) run++; else { if (run > best) { best = run; end = y; } run = 0; } }
        if (best < 6) continue;
        area += best; wide++; const top = on(x, end - 1), low = on(x, end - best); if (top) upper.push(top); if (low) lower.push(low);
      }
      return { upper, lower, open: area / Math.max(1, wide) ** 2 };
    });
    return { open: (lines[0].open + lines[1].open) / 2, lines: [lines[0], lines[1]] };
  };
}

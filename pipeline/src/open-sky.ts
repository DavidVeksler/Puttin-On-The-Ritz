/** How much of the sky the head's skin and hair see, and which way: baked again for whatever hair is on. The vertex data is what Concordia's materials read (bake.r, uv1). */
import * as THREE from 'three';
import type { HeroHuman } from '../baseline/src/humans/hero';
import type { HeadPlace } from './place';

const RAYS = 128, N = 512, SPAN = 0.62;
export function bakeOpen(renderer: THREE.WebGLRenderer, human: HeroHuman, place: HeadPlace, write = true, level = 0): { old: number[]; now: number[] } {
  const scene = new THREE.Scene(), target = new THREE.WebGLRenderTarget(N, N), camera = new THREE.OrthographicCamera(-SPAN / 2, SPAN / 2, SPAN / 2, -SPAN / 2, 0, 1.2), depth = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking, side: THREE.DoubleSide }), px = new Uint8Array(N * N * 4), parent = human.group.parent;
  const middle = place.middle.clone(); middle.y -= 0.03;
  const parts = human.meshes.filter(m => m.level === level && ['skin', 'hair', 'cloth'].includes(m.part)), solid = parts.map(m => { const b = new THREE.Mesh(m.mesh.geometry, depth); b.frustumCulled = false; return b; });
  scene.add(...solid);
  const receivers = parts.filter(m => m.part !== 'cloth').map(m => {
    const g = m.mesh.geometry, p = g.attributes.position, n = g.attributes.normal, ids: number[] = [], P = new THREE.Vector3();
    for (let i = 0; i < p.count; i++) if (P.fromBufferAttribute(p, i).distanceTo(middle) < 0.21) ids.push(i);
    return { part: m.part, g, p, n, ids, open: new Float32Array(ids.length), all: new Float32Array(ids.length), way: new Float32Array(ids.length * 3) };
  });
  const tone = renderer.toneMapping, clear = renderer.getClearColor(new THREE.Color()), alpha = renderer.getClearAlpha(); renderer.toneMapping = THREE.NoToneMapping; renderer.setClearColor(0xffffff, 1); // design-ok: depth 1 is empty
  const P = new THREE.Vector3(), V = new THREE.Vector3(), D = new THREE.Vector3();
  for (let r = 0; r < RAYS; r++) {
    const z = 1 - 2 * (r + 0.5) / RAYS, a = r * Math.PI * (1 + Math.sqrt(5)), s = Math.sqrt(1 - z * z); D.set(s * Math.cos(a), z, s * Math.sin(a));
    camera.position.copy(middle).addScaledVector(D, 0.6); camera.up.set(0, Math.abs(z) > 0.95 ? 0 : 1, Math.abs(z) > 0.95 ? 1 : 0); camera.lookAt(middle); camera.updateMatrixWorld(true);
    renderer.setRenderTarget(target); renderer.clear(); renderer.render(scene, camera); renderer.readRenderTargetPixels(target, 0, 0, N, N, px);
    for (const q of receivers) for (let k = 0; k < q.ids.length; k++) {
      const i = q.ids[k], c = q.part === 'hair' ? 0.5 : D.x * q.n.getX(i) + D.y * q.n.getY(i) + D.z * q.n.getZ(i);
      if (c <= 0) continue;
      q.all[k] += c; P.fromBufferAttribute(q.p, i); if (q.part === 'skin') P.addScaledVector(V.set(q.n.getX(i), q.n.getY(i), q.n.getZ(i)), 0.0015); P.addScaledVector(D, q.part === 'hair' ? 0.004 : 0.0015); V.copy(P).project(camera);
      const x = Math.floor((V.x + 1) / 2 * N), y = Math.floor((V.y + 1) / 2 * N); let seen = 1;
      if (x >= 0 && y >= 0 && x < N && y < N) { const o = (y * N + x) * 4, d = (px[o] + px[o + 1] / 256 + px[o + 2] / 65536) / 255; if (d < (V.z + 1) / 2 - 0.0008) seen = 0; }
      q.open[k] += c * seen; q.way[k * 3] += D.x * c * seen; q.way[k * 3 + 1] += D.y * c * seen; q.way[k * 3 + 2] += D.z * c * seen;
    }
  }
  renderer.setRenderTarget(null); renderer.toneMapping = tone; renderer.setClearColor(clear, alpha); if (parent) parent.add(human.group);
  const report = { old: [] as number[], now: [] as number[] };
  for (const q of receivers) {
    const wide = (name: string): THREE.Float32BufferAttribute => { const a = q.g.attributes[name], out = new Float32Array(a.count * a.itemSize); for (let i = 0; i < a.count; i++) for (let c = 0; c < a.itemSize; c++) out[i * a.itemSize + c] = a.getComponent(i, c); return new THREE.Float32BufferAttribute(out, a.itemSize); };
    const bake = wide('bake'), uv1 = wide('uv1');
    q.ids.forEach((i, k) => {
      const open = q.open[k] / Math.max(q.all[k], 1e-6); if (q.part === 'skin') { report.old.push(bake.getX(i)); report.now.push(open); }
      D.set(q.way[k * 3], q.way[k * 3 + 1], q.way[k * 3 + 2]); if (D.lengthSq() < 1e-8) D.set(q.n.getX(i), q.n.getY(i), q.n.getZ(i));
      const old = place.middle.y - q.p.getY(i), fade = q.part === 'hair' ? 1 : Math.min(1, Math.max(0, (0.17 - old) / 0.05));        // over to the shipped bake down the neck
      { let u = uv1.getX(i) * 2 - 1, v = uv1.getY(i) * 2 - 1; const w = 1 - Math.abs(u) - Math.abs(v); if (w < 0) [u, v] = [(1 - Math.abs(v)) * (u >= 0 ? 1 : -1), (1 - Math.abs(u)) * (v >= 0 ? 1 : -1)]; D.normalize().multiplyScalar(fade).addScaledVector(V.set(u, v, w).normalize(), 1 - fade); if (D.lengthSq() < 1e-8) D.copy(V); }
      const s = Math.abs(D.x) + Math.abs(D.y) + Math.abs(D.z); let x = D.x / s, y = D.y / s; if (D.z < 0) [x, y] = [(1 - Math.abs(y)) * (x >= 0 ? 1 : -1), (1 - Math.abs(x)) * (y >= 0 ? 1 : -1)];
      bake.setX(i, bake.getX(i) + ((q.part === 'hair' ? Math.min(1, open * 1.7) : open) - bake.getX(i)) * fade); uv1.setXY(i, x / 2 + 0.5, y / 2 + 0.5);
    });
    if (write) { q.g.setAttribute('bake', bake); q.g.setAttribute('uv1', uv1); }
  }
  target.dispose(); return report;
}

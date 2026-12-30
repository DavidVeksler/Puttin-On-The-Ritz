/** The shared eye and lash kit, fitted to a figure by rule: how far the lids stand open comes from the picture, everything else from the figure's own lid lines. */
import * as THREE from 'three';
import type { HeroHuman } from '../baseline/src/humans/hero';
import type { HeadPlace } from './place';

interface Lash { root: THREE.Vector3; shut: THREE.Vector3; at: number; length: number; vertex: number }
interface Lid { upper: Lash[]; lower: Lash[] }
const seeded = (seed: number) => () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const axis = (h: HeadPlace, x: number, y: number, z: number): THREE.Vector3 => new THREE.Vector3(x, y, z).applyMatrix3(h.turn).normalize();

/** The roots of today's lashes with how each moves when the eye shuts, sorted along the lid from the nose outwards. */
function lids(human: HeroHuman, place: HeadPlace): [Lid, Lid] {
  const mesh = human.meshes.find(m => m.part === 'fibres' && m.level === 0)!.mesh, g = mesh.geometry, p = g.attributes.position, uv = g.attributes.uv, index = g.index!, shut = g.morphAttributes.position![mesh.morphTargetDictionary!.blink];
  const parent = Int32Array.from({ length: p.count }, (_, i) => i), find = (i: number): number => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i; };
  for (let i = 0; i < index.count; i += 3) { const a = find(index.getX(i)); parent[find(index.getX(i + 1))] = a; parent[find(index.getX(i + 2))] = a; }
  const hairs = new Map<number, number[]>();
  for (let i = 0; i < p.count; i++) if (uv.getX(i) < 9.5) { const k = find(i); if (!hairs.has(k)) hairs.set(k, []); hairs.get(k)!.push(i); }
  const right = axis(place, 1, 0, 0), up = axis(place, 0, 1, 0), out: [Lid, Lid] = [{ upper: [], lower: [] }, { upper: [], lower: [] }], P = new THREE.Vector3();
  for (const own of hairs.values()) {
    if (own.length < 4) continue;
    const mid = own.reduce((s, i) => s.add(P.fromBufferAttribute(p, i)), new THREE.Vector3()).divideScalar(own.length), side = mid.distanceTo(place.eyes[0]) < mid.distanceTo(place.eyes[1]) ? 0 : 1, eye = place.eyes[side];
    let near = own[0], far = own[0], lo = 9, hi = 0;
    for (const i of own) { const d = P.fromBufferAttribute(p, i).distanceTo(eye); if (d < lo) { lo = d; near = i; } if (d > hi) { hi = d; far = i; } }
    const root = new THREE.Vector3().fromBufferAttribute(p, near), tip = new THREE.Vector3().fromBufferAttribute(p, far), to = root.clone().sub(eye);
    (tip.clone().sub(root).dot(up) > 0 ? out[side].upper : out[side].lower).push({ root, shut: new THREE.Vector3().fromBufferAttribute(shut, near), at: to.dot(right) * (side ? -1 : 1), length: tip.distanceTo(root), vertex: near });
  }
  for (const lid of out) for (const line of [lid.upper, lid.lower]) line.sort((a, b) => a.at - b.at);
  return out;
}
/** What an eye shows from the front: for each eye its visible area over its width squared, and the edge of the opening on the ball. */
export interface Seen { open: number; lines: [{ upper: THREE.Vector3[]; lower: THREE.Vector3[] }, { upper: THREE.Vector3[]; lower: THREE.Vector3[] }] }
export type Look = () => Seen;
/** n points along a seen edge from the nose outwards, each moving with the nearest of today's lashes when the eye shuts. */
function curve(edge: THREE.Vector3[], old: Lash[], n: number, eye: THREE.Vector3, right: THREE.Vector3, sign: number): Lash[] {
  const at = (p: THREE.Vector3): number => p.clone().sub(eye).dot(right) * sign, line = edge.map(p => ({ p, at: at(p) })).sort((x, y) => x.at - y.at), a = line[0].at, b = line[line.length - 1].at, wide = (b - a) / 22;
  return Array.from({ length: n }, (_, k) => {
    const x = a + (b - a) * k / (n - 1), root = new THREE.Vector3(); let w = 0, sx = 0;
    for (const l of line) { const f = Math.exp(-(((l.at - x) / wide) ** 2)); root.addScaledVector(l.p, f); w += f; sx += l.at * f; }
    root.divideScalar(w); root.addScaledVector(right, (x - sx / w) * sign);           // the ends are not drawn in by the smoothing
    let best = old[0]; for (const o of old) if (Math.abs(o.at - x) < Math.abs(best.at - x)) best = o;
    return { root, shut: best.shut, at: x, length: best.length, vertex: best.vertex };
  });
}

const height = (l: Lash, eye: THREE.Vector3, up: THREE.Vector3, blink: number): number => l.root.clone().addScaledVector(l.shut, blink).sub(eye).dot(up);

export function openEyes(human: HeroHuman, place: HeadPlace, picture: { open: number[] }, brow: number[], look: Look): void {
  const both = lids(human, place), up = axis(place, 0, 1, 0), right = axis(place, 1, 0, 0), front = axis(place, 0, 0, 1);
  // How far the lids hang at rest: the weight of the blink at which as much of the eye shows as in the picture.
  const want = (picture.open[0] + picture.open[1]) / 2, hang = human as unknown as { lids: number; lastTime: number }, at = (blink: number): Seen => { hang.lids = blink; hang.lastTime = NaN; human.update(0, false); return look(); };
  let lo = -0.45, hi = 0.6;
  for (let i = 0; i < 9; i++) { const m = (lo + hi) / 2; if (at(m).open > want) lo = m; else hi = m; }
  const rest = (lo + hi) / 2, seen = at(rest);
  human.group.userData.lids = { rest, want, got: seen.open };
  const lines = seen.lines.map((l, side) => ({ upper: curve(l.upper, both[side].upper, 48, place.eyes[side], right, side ? -1 : 1), lower: curve(l.lower, both[side].lower, 48, place.eyes[side], right, side ? -1 : 1) }));
  // The figure's shape is the shut lids' shape less the closing: what moves by `rest` already stands there.
  for (const l of lines) for (const k of [...l.upper, ...l.lower]) k.root.addScaledVector(k.shut, -rest);
  // ---- the ball: whites that are not white, shade under the lids, a soft light in the cornea
  const radius = lines[0].upper.reduce((m, l) => m + l.root.clone().addScaledVector(l.shut, rest).distanceTo(place.eyes[0]), 0) / 48, fit = (line: Lash[], side: number, blink: number): THREE.Vector3 => {
    // least squares y = a + b x + c x^2, in eye radii
    const m = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
    for (const l of line) { const x = l.at * (side ? -1 : 1) / radius, y = height(l, place.eyes[side], up, blink) / radius, r = [1, x, x * x]; for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) m[i][j] += r[i] * r[j]; m[i][3] += r[i] * y; } }
    for (let i = 0; i < 3; i++) for (let k = 0; k < 3; k++) if (k !== i) { const f = m[k][i] / m[i][i]; for (let j = i; j < 4; j++) m[k][j] -= f * m[i][j]; }
    return new THREE.Vector3(m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]);
  };
  const both_ = (which: 'upper' | 'lower', b: number): number[][] => lines.map((l, s) => fit(l[which], s, b).toArray()), less = (a: number[][], b: number[][]): number[][] => a.map((r, s) => r.map((x, k) => x - b[s][k]));
  // The edges are straight lines in the weight of the blink: two of them say where the lids are at any.
  const up0 = both_('upper', 0), low0 = both_('lower', 0); human.group.userData.lidLines = { rest, up: up0, upShut: less(both_('upper', 1), up0), low: low0, lowShut: less(both_('lower', 1), low0) };
  const uniforms = { uLidUp: { value: lines.map((l, s) => fit(l.upper, s, rest)) }, uLidLow: { value: lines.map((l, s) => fit(l.lower, s, rest)) } }, eye = human.materials.eyes, before = eye.onBeforeCompile;
  eye.onBeforeCompile = (shader, renderer) => {
    before.call(eye, shader, renderer); Object.assign(shader.uniforms, uniforms);
    const swap = (from: string, to: string): void => { if (!shader.fragmentShader.includes(from)) throw new Error(`Eyes: the shader has no ${from}`); shader.fragmentShader = shader.fragmentShader.replace(from, to); };
    swap('float eyeIris = 0.0', 'uniform vec3 uLidUp[2], uLidLow[2];\nfloat lidShade = 1.0, eyeDome = 0.0;\nfloat eyeIris = 0.0');
    swap('ball = transpose(', /* glsl */`{
      vec3 u = vBall.x < 0.5 ? uLidUp[0] : uLidUp[1], d = vBall.x < 0.5 ? uLidLow[0] : uLidLow[1];
      float over = u.x + u.y * ball.x + u.z * ball.x * ball.x - ball.y, under = ball.y - d.x - d.y * ball.x - d.z * ball.x * ball.x;
      lidShade = mix( 0.42, 1.0, smoothstep( -0.02, 0.30, over ) ) * mix( 0.72, 1.0, smoothstep( 0.0, 0.12, under ) );
    }
    ball = transpose(`);
    swap('diffuseColor.rgb = mix( white, iris, eyeIris );', 'white *= vec3( 0.92, 0.88, 0.85 ); eyeDome = dome;\ndiffuseColor.rgb = mix( white, iris * 1.15, eyeIris ) * lidShade;');
    swap('reflectedLight.directSpecular += saturate( dot( geometryNormal, directLight.direction ) )', /* glsl */`{
      // The bright sky about a light, or its shade, mirrored in the cornea: some degrees wide, so it is there from any distance a face is seen from.
      float glint = dot( reflect( -geometryViewDir, geometryNormal ), directLight.direction );
      reflectedLight.directSpecular += smoothstep( 0.974, 0.982, glint ) * eyeDome * directLight.color * sun * 0.75;
    }
    reflectedLight.directSpecular += saturate( dot( geometryNormal, directLight.direction ) )`);
  };
  eye.customProgramCacheKey = () => 'human-eye-kit-v1'; eye.needsUpdate = true;
  // ---- lashes: a dark line at the edge of the upper lid, and hairs in small groups that leave it forwards and turn up
  const mesh = human.meshes.find(m => m.part === 'fibres' && m.level === 0)!.mesh, old = mesh.geometry, oldMoves = old.morphAttributes.position!, names = ['position', 'normal', 'uv', 'uv1', 'bake', 'skinIndex', 'skinWeight'] as const;
  const data = Object.fromEntries(names.map(n => [n, [] as number[]])) as Record<typeof names[number], number[]>, moves = oldMoves.map(() => [] as number[]), faces: number[] = [];
  const count = old.attributes.position.count, blink = mesh.morphTargetDictionary!.blink;
  for (const n of names) { const a = old.attributes[n]; for (let i = 0; i < count; i++) for (let k = 0; k < a.itemSize; k++) data[n].push(a.getComponent(i, k)); }
  oldMoves.forEach((a, m) => { for (let i = 0; i < count; i++) moves[m].push(a.getX(i), a.getY(i), a.getZ(i)); });
  for (let i = 0; i < old.index!.count; i += 3) if (old.attributes.uv.getX(old.index!.getX(i)) >= 9.5) faces.push(old.index!.getX(i), old.index!.getX(i + 1), old.index!.getX(i + 2));
  const put = (p: THREE.Vector3, across: THREE.Vector3, half: number, from: Lash, shade: number): number => {
    const i = data.position.length / 3, v = from.vertex;
    data.position.push(p.x, p.y, p.z); data.normal.push(front.x, front.y, front.z); data.uv.push(shade, 0); data.uv1.push(0.5, 0.5);
    data.bake.push(across.x / 2 + 0.5, across.y / 2 + 0.5, across.z / 2 + 0.5, Math.min(1, half / 0.0002));
    for (let k = 0; k < 4; k++) { data.skinIndex.push(old.attributes.skinIndex.getComponent(v, k)); data.skinWeight.push(old.attributes.skinWeight.getComponent(v, k)); }
    moves.forEach((m, k) => { if (k === blink) m.push(from.shut.x, from.shut.y, from.shut.z); else { const a = oldMoves[k]; m.push(a.getX(v), a.getY(v), a.getZ(v)); } });
    return i;
  };
  const ribbon = (path: THREE.Vector3[], half: number[], across: THREE.Vector3[], from: Lash[], shade: number): void => {
    let last: [number, number] | undefined;
    path.forEach((p, k) => {
      const a = across[k], row: [number, number] = [put(p.clone().addScaledVector(a, half[k]), a, half[k], from[k], shade), put(p.clone().addScaledVector(a, -half[k]), a.clone().negate(), half[k], from[k], shade)];
      if (last) faces.push(last[0], last[1], row[0], row[0], last[1], row[1]);
      last = row;
    });
  };
  lines.forEach((lid, side) => {
    const rng = seeded(11 + side), eyeAt = place.eyes[side], out = side ? -1 : 1;
    for (const [line, hairs, sign] of [[lid.upper, 150, 1], [lid.lower, 62, -1]] as const) {
      const lengths = both[side][sign > 0 ? 'upper' : 'lower'].map(l => l.length).sort((a, b) => a - b), long = lengths[Math.floor(lengths.length * 0.75)] * (sign > 0 ? 1.12 : 1);
      const ahead = (l: Lash): THREE.Vector3 => l.root.clone().addScaledVector(l.root.clone().sub(eyeAt).normalize(), 0.0004);
      if (sign > 0) ribbon(line.map(ahead), line.map((_, k) => 0.00024 * Math.min(1, k / 6, (47 - k) / 3 + 0.3)), line.map(() => up.clone()), line, 0.1);
      let group = 0, lean = 0, rise = 0;
      for (let h = 0; h < hairs; h++) {
        if (group-- <= 0) { group = 1 + Math.floor(rng() * 3); lean = (rng() - 0.5) * 0.22; rise = rng() - 0.5; }
        const t = Math.min(0.985, Math.max(0.05, (h + rng() * 0.8) / hairs)), l = line[Math.round(t * 47)], fan = (t - 0.40) * 1.25 * out + lean + (rng() - 0.5) * 0.1;
        const away = front.clone().multiplyScalar(0.95).addScaledVector(l.root.clone().sub(eyeAt).normalize(), 0.35).addScaledVector(right, fan).normalize(), grow = long * (0.42 + 0.58 * Math.sin(Math.PI * Math.min(1, t * 0.8 + 0.13))) * (0.72 + 0.34 * rng());
        const bend = sign > 0 ? 0.44 + 0.14 * rise : -(0.34 + 0.1 * rise), across = away.clone().cross(up).normalize(), wide = 0.000115 * (sign > 0 ? 1 : 0.72) * (0.85 + 0.3 * rng()), path: THREE.Vector3[] = [], half: number[] = [];
        for (let k = 0; k <= 4; k++) { const f = k / 4; path.push(ahead(l).addScaledVector(away, grow * (f - 0.26 * f * f)).addScaledVector(up, grow * (bend * f * f - (sign > 0 ? 0.16 * f : 0)))); half.push(wide * (1 - f * f * 0.92)); }
        ribbon(path, half, path.map(() => across), path.map(() => l), rng() * 0.98);
      }
    }
  });
  const g = new THREE.BufferGeometry(); for (const n of names) g.setAttribute(n, n === 'skinIndex' ? new THREE.Uint16BufferAttribute(data[n], 4) : new THREE.Float32BufferAttribute(data[n], old.attributes[n].itemSize));
  g.morphAttributes.position = moves.map(m => new THREE.Float32BufferAttribute(m, 3)); g.morphTargetsRelative = true; g.setIndex(faces); g.boundingSphere = old.boundingSphere; mesh.geometry = g;
  // The coarser levels have no blink: their lids and lashes stand as at rest.
  const still = human.meshes.find(m => m.part === 'fibres' && m.level === 1)?.mesh;
  if (still) { const s = g.clone(), p = s.attributes.position; s.morphAttributes = {}; for (let i = 0; i < p.count; i++) p.setXYZ(i, p.getX(i) + rest * moves[blink][i * 3], p.getY(i) + rest * moves[blink][i * 3 + 1], p.getZ(i) + rest * moves[blink][i * 3 + 2]); s.boundingSphere = old.boundingSphere; still.geometry = s; still.updateMorphTargets(); }
  const fine = human.meshes.find(m => m.part === 'skin' && m.level === 0)!.mesh, fp = fine.geometry.attributes.position, fm = fine.geometry.morphAttributes.position![fine.morphTargetDictionary!.blink], near: number[] = [], A = new THREE.Vector3(), B = new THREE.Vector3();
  for (let i = 0; i < fp.count; i++) if (place.eyes.some(e => A.fromBufferAttribute(fp, i).distanceTo(e) < 0.045)) near.push(i);
  for (const { mesh: skin } of human.meshes.filter(m => m.part === 'skin' && m.level > 0)) {
    const q = skin.geometry.attributes.position;
    for (let i = 0; i < q.count; i++) {
      A.fromBufferAttribute(q, i); if (!place.eyes.some(e => A.distanceTo(e) < 0.04)) continue;
      const best = near.map(v => ({ v, d: B.fromBufferAttribute(fp, v).distanceTo(A) })).sort((x, y) => x.d - y.d).slice(0, 4), sum = best.reduce((s, b) => s + 1 / (b.d + 1e-5), 0);
      for (const b of best) A.addScaledVector(B.fromBufferAttribute(fm, b.v), rest / (b.d + 1e-5) / sum);
      q.setXYZ(i, A.x, A.y, A.z);
    }
  }
  const fibres = human.materials.fibres; fibres.color.setRGB(brow[0], brow[1], brow[2]); (fibres.userData.uniforms as { uLash: { value: THREE.Color } }).uLash.value.setRGB(0.012, 0.009, 0.008);
}

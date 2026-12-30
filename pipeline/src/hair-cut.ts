/** A shared cut on a person's own skull. */
import * as THREE from 'three';
import type { HeroHuman } from '../baseline/src/humans/hero';
import { hairCardMaterial, type HairLook } from '../baseline/src/humans/hair';
import { lookOf } from '../baseline/src/humans/hero';
import { turned, type HeadPlace } from './place';

export interface Cut { middle: number[]; side: number; sheet: string; ends: number; mean: Skull; rows: number; points: number[]; half: number[]; column: number[]; twist: number[]; /** Stubble stands up and has no sheen along the strand: with one, it turns light or dark wherever its direction turns. */ sheen?: number; /** 1: strands grow from the scalp; 0: tufts without a root. */ rooted: number;
  /** Cards on one person's own guides, in the figure's metres: which way each point faces (thousandths), 0 the scalp, 1 the tail that swings (src/humans/card-tail.ts), 2 a loose strand, 3 the hairline (drawn from the hair to the edge, where it frays), and how much of its guide a card covers. */ faces?: number[]; kind?: number[]; reach?: number[];
  coat: { around: number; up: number; points: number[]; fade: number[] };
  /** Hair that hangs past the jaw: it falls and comes to rest on the wearer (drape). `wave`: how far it swings to the side, over what length (metres), how much neighbours swing alike (0..1). `loose`: in front, curls of this size and length instead, many thin ones side by side that open towards the ends: a few thick ones there wind round each other like a braid. */ drape?: { gap: number; front: number; wave?: [number, number, number]; loose?: [number, number] } }
export interface Skull { az: number; el: number; mm10: number[] }
const radiusOf = (s: Skull, x: number, y: number, z: number): number => {
  const a = ((Math.atan2(x, -y) / (2 * Math.PI) * s.az) % s.az + s.az) % s.az, e = Math.min(s.el - 1.001, Math.max(0, (Math.asin(Math.min(1, Math.max(-1, z))) + Math.PI / 4) / (Math.PI * 0.75) * (s.el - 1)));
  const i = Math.floor(a) % s.az, k = (i + 1) % s.az, j = Math.floor(e), u = a - Math.floor(a), v = e - j, at = (r: number, c: number): number => s.mm10[r * s.az + c] / 1e4;
  return (at(j, i) * (1 - u) + at(j, k) * u) * (1 - v) + (at(j + 1, i) * (1 - u) + at(j + 1, k) * u) * v;
};
const oct = (d: THREE.Vector3): [number, number] => { const s = Math.abs(d.x) + Math.abs(d.y) + Math.abs(d.z); let x = d.x / s, y = d.y / s; if (d.z < 0) [x, y] = [(1 - Math.abs(y)) * (x >= 0 ? 1 : -1), (1 - Math.abs(x)) * (y >= 0 ? 1 : -1)]; return [x / 2 + 0.5, y / 2 + 0.5]; };

/** How far skin and clothes stand out to the back (or the front) of the figure, over its width and height: 6 mm cells, smoothed, so that hair lies on it as a sheet does. */
function relief(human: HeroHuman, side: THREE.Vector3, ahead: THREE.Vector3, middle: THREE.Vector3, below: number): (x: number, y: number) => number {
  const cell = 0.006, W = 90, H = 110, top = 20, none = -9, field = new Float32Array(W * H).fill(none), v = [0, 1, 2].map(() => new THREE.Vector3()), at = (p: THREE.Vector3): number[] => [p.dot(side) / cell + W / 2, top - p.y / cell, p.dot(ahead)];
  for (const m of human.meshes) if (m.level === 0 && (m.part === 'skin' || m.part === 'cloth')) {
    const g = m.mesh.geometry, a = g.attributes.position, index = g.index!;
    for (let i = 0; i < index.count; i += 3) {
      const q = v.map((p, k) => at(p.fromBufferAttribute(a, index.getX(i + k)).sub(middle))); if (Math.min(q[0][1], q[1][1], q[2][1]) > H || Math.max(q[0][1], q[1][1], q[2][1]) < 0 || Math.min(q[0][1], q[1][1], q[2][1]) < top + below / cell) continue;
      const n = Math.max(1, Math.min(24, Math.ceil(1.5 * Math.max(Math.hypot(q[0][0] - q[1][0], q[0][1] - q[1][1]), Math.hypot(q[1][0] - q[2][0], q[1][1] - q[2][1]), Math.hypot(q[2][0] - q[0][0], q[2][1] - q[0][1])))));
      for (let u = 0; u <= n; u++) for (let w = 0; w <= n - u; w++) { const f = [u / n, w / n, 1 - (u + w) / n], x = Math.round(q[0][0] * f[0] + q[1][0] * f[1] + q[2][0] * f[2]), y = Math.round(q[0][1] * f[0] + q[1][1] * f[1] + q[2][1] * f[2]); if (x >= 0 && x < W && y >= 0 && y < H) field[y * W + x] = Math.max(field[y * W + x], q[0][2] * f[0] + q[1][2] * f[1] + q[2][2] * f[2]); }
    }
  }
  // where there is nothing (beside the neck) the nearest thing below or beside counts, less a slope: hair does not fall over an edge
  for (let pass = 0; pass < 3; pass++) { for (let y = 1; y < H; y++) for (let x = 1; x < W - 1; x++) { const k = y * W + x; field[k] = Math.max(field[k], Math.max(field[k - 1], field[k + 1], field[k - W]) - cell * 1.3); } for (let y = H - 2; y >= 0; y--) for (let x = W - 2; x > 0; x--) { const k = y * W + x; field[k] = Math.max(field[k], Math.max(field[k + 1], field[k - 1], field[k + W]) - cell * 1.3); } }
  const soft = field.slice();
  for (let pass = 0; pass < 4; pass++) for (const step of [1, W]) { const old = soft.slice(); for (let k = 2 * W; k < W * H - 2 * W; k++) soft[k] = (old[k - 2 * step] + old[k + 2 * step] + 4 * (old[k - step] + old[k + step]) + 6 * old[k]) / 16; }
  return (x, y) => { const u = Math.min(W - 2.001, Math.max(1, x / cell + W / 2)), w = Math.min(H - 4.001, Math.max(3, top - y / cell)), i = Math.floor(u), j = Math.floor(w), f = u - i, g = w - j, k = j * W + i; return (soft[k] * (1 - f) + soft[k + 1] * f) * (1 - g) + (soft[k + W] * (1 - f) + soft[k + W + 1] * f) * g; };
}
/** Long hair: from the jaw down the curtain goes behind the shoulders, what grows at the temples in front of them (`front`: up to how many degrees from the face), and lies on what is there. */
function drape(paths: { p: THREE.Vector3[]; out: THREE.Vector3[] }[], human: HeroHuman, how: NonNullable<Cut['drape']>, side: THREE.Vector3, back: THREE.Vector3, middle: THREE.Vector3, scale: number): void {
  const ahead = back.clone().negate(), lies = [relief(human, side, back, middle, -9), relief(human, side, ahead, middle, 0.125 * scale)], q = new THREE.Vector3(), smooth = (a: number, b: number, x: number): number => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); }, seeded = (i: number, k: number): number => { const x = Math.sin(i * 12.9898 + k * 78.233) * 43758.5453; return x - Math.floor(x); };
  // which strands lie on top at the jaw, among those that hang beside one another: they stay on top all the way down
  const order = new Map<number, number>(), beside = new Map<number, { i: number; r: number }[]>();
  paths.forEach((c, i) => { const p = c.p[Math.max(1, c.p.findIndex(p => p.y < middle.y - 0.05 * scale))]; q.copy(p).sub(middle); const k = Math.round(Math.atan2(q.dot(side), q.dot(back)) * 9); if (!beside.has(k)) beside.set(k, []); beside.get(k)!.push({ i, r: Math.hypot(q.dot(side), q.dot(back)) }); });
  for (const all of beside.values()) all.sort((a, b) => a.r - b.r).forEach((e, n) => order.set(e.i, (n + 0.5) / all.length));
  paths.forEach((c, i) => {
    const jaw = Math.max(1, c.p.findIndex(p => p.y < middle.y - 0.05 * scale)); if (c.p[c.p.length - 1].y >= middle.y - 0.05 * scale) return;
    // strands that hang together make a lock: they go the same way and swing together, and lie closer the further down
    q.copy(c.p[jaw]).sub(middle); const x0 = q.dot(side), rank = order.get(i)!, [size0, length0, alike] = how.wave ?? [0, 1, 1], angle = Math.atan2(x0, -q.dot(back)) * 180 / Math.PI, deep = Math.floor(rank * 3), wide = size0 ? Math.min(12, Math.max(7, length0 * 90)) : 4, lock = Math.round(angle / wide + deep * 0.37), id = lock * 7 + deep, home = (lock - deep * 0.37) * wide;
    const front = Math.abs(home) < how.front + 14 * (seeded(id, 1) - 0.5), loose = front ? how.loose : undefined, [size, length] = loose ?? [size0, length0], curl = i % 53, way = front ? ahead : back, on = lies[front ? 1 : 0], layer = how.gap + 0.013 * rank, spread = size ? 0.62 : 1, sign = Math.sign(home) || 1;
    const middleOf = loose ? sign * (0.040 + 0.062 * seeded(curl, 2)) : front ? sign * (0.050 + 0.046 * seeded(id, 2)) : sign * Math.min(Math.abs(Math.sin(home * Math.PI / 180)) * 0.088, 0.088), lane = middleOf + (front ? (loose ? 0.012 : 0.020) * (seeded(i, 3) - 0.5) : (sign * Math.min(Math.abs(x0) * 0.92, 0.088) - middleOf) * spread) + 0.005 * (seeded(i, 6) - 0.5);
    let phase = 0, long = 0; const start = loose ? 1.3 * Math.sin(home / 25) + 1.6 * (seeded(curl, 4) - 0.5) + 0.35 * (seeded(i, 5) - 0.5) : (1 - alike) * 6.283 * seeded(id, 4) + alike * 1.2 * Math.sin(home / 25) + 0.5 * (seeded(i, 5) - 0.5), pitch = length * (1 + (loose ? 0.35 : 0.3) * (seeded(loose ? curl : id, 5) - 0.5));
    for (let k = 1; k < c.p.length; k++) {
      long += c.p[k].distanceTo(c.p[k - 1]); q.copy(c.p[k]).sub(middle); const y = q.y / scale, t = front ? smooth(-0.09, -0.21, y) : smooth(-0.045, -0.17, y), grow = size * smooth(0.075, -0.05, y) * smooth(0, 0.07, long); phase = (0.1 - y) / pitch * 6.283;
      let x = q.dot(side), z = q.dot(way); x += (lane - x) * t + grow * Math.sin(start + phase); const rest = on(x, q.y) + layer + grow * 0.6 * (1 + Math.cos(start + phase)), over = rest - z;
      // it meets what it lies on softly, and hangs no more than a little off it
      z += t * (over > 0 ? over : over * 0.75) + (1 - t) * grow * Math.cos(start + phase) * 0.6;
      c.p[k].copy(middle).addScaledVector(side, x).addScaledVector(way, z); c.p[k].y = middle.y + q.y; c.out[k].lerp(way, 0.8 * t).addScaledVector(side, 28 * grow * Math.sin(start + phase)).normalize();
    }
  });
}

/** The levels of detail, by one rule for every cut: a share of the cards, evenly over the head, each as much wider, with fewer points along it and a coarser coat. */
const LEVELS = [{ keep: 1, rows: 0, wide: 1, around: 1, up: 12 }, { keep: 0.5, rows: 5, wide: 1.45, around: 1, up: 12 }, { keep: 0.22, rows: 4, wide: 2.1, around: 2, up: 6 }, { keep: 0.07, rows: 3, wide: 3.6, around: 4, up: 5 }];
export function cutHair(human: HeroHuman, place: HeadPlace, cut: Cut, skull: Skull, strands: THREE.Texture): void {
  const own = human.meshes.filter(m => m.part === 'hair');
  const middle = turned(place, cut.middle).multiplyScalar(place.scale).add(place.middle);
  // From the mean skull to this one: moved out or in with the scalp below. Hair that hangs moves with the widest part of the head, from which it hangs.
  const side = Math.sin(cut.side * Math.PI / 180), onto = (all: number[], i: number): { p: THREE.Vector3; out: THREE.Vector3 } => {
    const v = [all[i * 3] / 1e5, all[i * 3 + 1] / 1e5, all[i * 3 + 2] / 1e5], r = Math.hypot(...v), d = v.map(x => x / r), moved = (a: number[]): number => radiusOf(skull, a[0], a[1], a[2]) - radiusOf(cut.mean, a[0], a[1], a[2]); let shift = d.map(x => x * moved(d));
    if (d[2] < side) {
      const flat = Math.hypot(d[0], d[1]), k = Math.cos(cut.side * Math.PI / 180) / flat, c = [d[0] * k, d[1] * k, side], w = Math.min(1, Math.max(0, r - radiusOf(cut.mean, d[0], d[1], d[2])) / 0.02), m = moved(c); shift = shift.map((x, j) => x * (1 - w) + c[j] * m * w);
      d[2] *= 1 - w; // it faces outwards, not down
    }
    return { p: turned(place, v.map((x, j) => x + shift[j])).multiplyScalar(place.scale).add(middle), out: turned(place, d).normalize() };
  };
  const faces = cut.faces, paths = faces ? cut.half.map((_, c) => { const row = (all: number[], by: number): THREE.Vector3[] => Array.from({ length: cut.rows }, (_, k) => new THREE.Vector3().fromArray(all, (c * cut.rows + k) * 3).divideScalar(by)); return { p: row(cut.points, 1e5), out: row(faces, 1e3) }; }) : cut.half.map((_, c) => { const row = Array.from({ length: cut.rows }, (_, k) => onto(cut.points, c * cut.rows + k)); return { p: row.map(q => q.p), out: row.map(q => q.out) }; });
  if (cut.drape) { const flat = (v: number[]): THREE.Vector3 => { const t = turned(place, v); t.y = 0; return t.normalize(); }; drape(paths, human, cut.drape, flat([1, 0, 0]), flat([0, 1, 0]), middle, place.scale); }
  // Whoever lies on something has their hair between the head and what it rests on. Nowhere at the back may it reach deeper than the hair and skin they were posed with, taken as a map of depth seen from behind.
  const back = turned(place, [0, 1, 0]).normalize(), lies = back.y < -0.5, N = 48, CELL = 0.008, depth = new Float32Array(N * N).fill(-1), across = turned(place, [1, 0, 0]).normalize(), up = turned(place, [0, 0, 1]).normalize(), v = new THREE.Vector3();
  const cell = (): number => { const a = Math.round(v.dot(across) / CELL + N / 2), b = Math.round(v.dot(up) / CELL + N / 2); return a < 0 || b < 0 || a >= N || b >= N ? -1 : b * N + a; };
  if (lies) {
    for (const m of human.meshes.filter(m => m.level === 0 && (m.part === 'hair' || m.part === 'skin'))) { const p = m.mesh.geometry.attributes.position; for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i).sub(middle); const c = cell(); if (c >= 0) depth[c] = Math.max(depth[c], v.dot(back)); } }
    // a cell between two strands takes the depth beside it
    for (let turn = 0; turn < 3; turn++) { const was = depth.slice(); for (let c = N + 1; c < N * N - N - 1; c++) if (was[c] < 0) depth[c] = Math.max(was[c - 1], was[c + 1], was[c - N], was[c + N]); }
  }
  const press = (all: number[]): void => { if (lies) for (let i = 0; i < all.length; i += 3) { v.fromArray(all, i).sub(middle); const c = cell(), d = v.dot(back); if (c >= 0 && d > 0.03 && depth[c] > 0 && d > depth[c] - 0.002) v.addScaledVector(back, depth[c] - 0.002 - d).add(middle).toArray(all, i); } };
  const build = (L: typeof LEVELS[number]): THREE.BufferGeometry => {
  const position: number[] = [], normal: number[] = [], uv: number[] = [], uv1: number[] = [], uv2: number[] = [], bake: number[] = [], index: number[] = [], whole = L.rows ? Math.max(L.rows, Math.round(cut.rows * L.rows / 9)) : cut.rows;
  for (let c = 0; c < cut.half.length; c++) {
    if ((c * 0.6180339887) % 1 >= L.keep) continue;
    const path: THREE.Vector3[] = [], out: THREE.Vector3[] = [], base = position.length / 3, kind = cut.kind?.[c] ?? 0, n = kind === 3 ? Math.max(3, Math.round(whole / 2)) : whole; // the hairline's strands are short
    for (let k = 0; k < n; k++) { const x = k / (n - 1) * (cut.rows - 1), i = Math.min(cut.rows - 2, Math.floor(x)), own = paths[c]; path.push(own.p[i].clone().lerp(own.p[i + 1], x - i)); out.push(own.out[i].clone().lerp(own.out[i + 1], x - i).normalize()); }
    for (let k = 0; k < n; k++) {
      const f = k / (n - 1), along = path[Math.min(n - 1, k + 1)].clone().sub(path[Math.max(0, k - 1)]).normalize(), across = along.clone().cross(out[k]).normalize().applyAxisAngle(along, cut.twist[c]), half = L.wide * cut.half[c] / 1e5 * place.scale * (kind === 3 ? 1 - 0.85 * f ** 3 : cut.rooted ? 0.85 + 0.45 * f - 0.80 * f * f : 1), face = across.clone().cross(along).normalize(), t = oct(along), open = oct(out[k]);
      for (const s of [-1, 1]) {
        // bent round the head: the edges lie a little lower than the middle would
        const p = path[k].clone().addScaledVector(across, half * s).addScaledVector(out[k], -half * half / 0.18), around = out[k].clone().addScaledVector(face, 0.35).addScaledVector(across, 0.35 * s).normalize();
        position.push(p.x, p.y, p.z); normal.push(around.x, around.y, around.z); uv.push((cut.column[c] + (s < 0 ? 0.02 : 0.98)) / 8, kind === 0 && faces ? 0.8 * f : f); uv1.push(...open); uv2.push(...t);
        // the tail's place on its guides, up to 0.9 (card-tail.ts); 1 is hair that keeps to the head
        bake.push(1, 0.4, !cut.rooted ? 0.25 + 0.5 * f : kind === 1 ? 0.35 + 0.65 * f : faces ? 0.35 * f : f, kind === 1 ? 0.9 * f * cut.reach![c] : 1);
      }
      if (k) { const a = base + k * 2; index.push(a - 2, a - 1, a, a, a - 1, a + 1); }
    }
  }
  {
    const { points, fade } = cut.coat, base = position.length / 3, around = cut.coat.around / L.around, up = L.up, row = (j: number): number => Math.round(j / (up - 1) * (cut.coat.up - 1)) * cut.coat.around;
    // one column more than there are directions, so that the strands' pattern closes
    for (let j = 0; j < up; j++) for (let i = 0; i <= around; i++) {
      const at = row(j) + i % around * L.around, { p, out } = onto(points, at), above = onto(points, row(Math.min(up - 1, j + 1)) + i % around * L.around).p, below = onto(points, row(Math.max(0, j - 1)) + i % around * L.around).p, t = below.sub(above).normalize(), wave = Math.abs((i % 4) / 2 - 1);
      // a flat facet cuts into the round of the head: the coat is lifted by as much
      if (L.around > 1) p.addScaledVector(out, 0.1 * (1 - Math.cos(Math.PI / around) + 1 - Math.cos(Math.PI / 4 / (up - 1))));
      position.push(p.x, p.y, p.z); normal.push(out.x, out.y, out.z); uv.push((Math.floor(i / 4) % 8 + 0.32 + 0.36 * wave) / 8, j / up * 1.4); uv1.push(...oct(out)); uv2.push(...oct(t)); bake.push(0.6, 0, fade[at], 1);
      if (j && i) { const a = base + j * (around + 1) + i, b = a - around - 1; index.push(b - 1, b, a - 1, a - 1, b, a); }
    }
  }
  press(position); const g = new THREE.BufferGeometry(), count = position.length / 3, set = (name: string, data: number[], size: number): void => { g.setAttribute(name, new THREE.Float32BufferAttribute(data, size)); };
  set('position', position, 3); set('normal', normal, 3); set('uv', uv, 2); set('uv1', uv1, 2); set('uv2', uv2, 2); set('bake', bake, 4); g.setIndex(index);
  const bones = own[0].mesh.skeleton.bones, bone = bones.findIndex(b => b.name === 'Head'), chest = bones.findIndex(b => b.name === 'Spine2');
  g.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(Array.from({ length: count * 4 }, (_, i) => (i % 4 ? i % 4 === 1 && cut.drape ? chest : 0 : bone)), 4));
  // what lies on the shoulders goes with them, not with the head
  const rests = (i: number): number => { if (!cut.drape) return 0; const t = Math.min(1, Math.max(0, (middle.y - 0.19 * place.scale - position[i * 3 + 1]) / 0.12)); return 0.9 * t * t * (3 - 2 * t); };
  set('skinWeight', Array.from({ length: count * 4 }, (_, i) => (i % 4 === 0 ? 1 - rests(i >> 2) : i % 4 === 1 ? rests(i >> 2) : 0)), 4);
  g.boundingSphere = own[0].mesh.geometry.boundingSphere; return g;
  };
  for (const m of own) m.mesh.geometry = build(LEVELS[m.level]);
  const look = lookOf(human.id).hair, tone = (hex: THREE.ColorRepresentation, k: number): THREE.Color => new THREE.Color(hex).multiplyScalar(k), light = 'color' in look ? 1 + Math.exp(-14 * new THREE.Color(look.color).g) : 1,
    // short hair has one colour today; dark hair is lighter in its tips and shine, grey hair is so already
    colours: HairLook = 'tip' in look ? look : { root: look.color, tip: tone(look.color, 0.35 + 0.75 * light), gloss: tone(look.color, (cut.rooted ? 7 : 3.5) * (cut.sheen ?? 1) * (light - 0.72) / 0.9) };
  const plain = (c: THREE.ColorRepresentation): string => `#${new THREE.Color(c).getHexString()}`; human.group.userData.hairLook = { root: plain(colours.root), tip: plain(colours.tip), gloss: plain(colours.gloss) };
  const old = human.materials.hair, shared = human.materials.skin.userData.uniforms as { uMicro: { value: THREE.Texture } };
  strands.anisotropy = 8; strands.wrapT = THREE.RepeatWrapping; const material = hairCardMaterial({ ...colours, short: cut.ends }, { strands, micro: shared.uMicro.value } as never); material.envMap = old.envMap; human.materials.hair = material; for (const m of own) m.mesh.material = material;
}

/**
 * The walk of the hero humans (docs/specs/character-refinement-spec.md section 3). The crowds' walk (src/characters.ts `animateCharacter`) swings joints and lets the feet
 * fall where they may; beside a visitor that shows. Here the feet come first: heel, flat sole, ball, toes, each still on the floor while it carries. The pelvis rides over
 * them, the legs are solved between the two, and the trunk, arms and head answer the pelvis.
 *
 * One cycle is worked out once per person into a table; a frame reads two rows. Pure numbers in the figure's space: metres, y up, facing +z, left at +x. A cycle counts in turns from the right heel strike.
 * Signs of a turn about x: thigh or arm forward is negative, knee bent positive, toes down positive, trunk forward positive.
 */
import * as THREE from 'three';

export interface GaitStyle {
  /** Metres covered in a cycle (two steps), and seconds for it. */ stride: number; period: number;
  /** Between the ankles, across. */ width: number;
  /** Degrees a foot turns out. */ toeOut: number;
  /** Share of the common arm swing, and of the common turn and tilt of the pelvis. */ arms: number; hips: number;
  /** Degrees: the trunk's lean, and a stoop of upper back and neck. */ lean: number; stoop: number;
  /** Degrees the upper arms stand off the side, and the common bend of the elbows. */ off: number; elbow: number;
}

export interface GaitBone { name: string; parent: number; /** In the parent's frame. */ at: THREE.Vector3; /** Orientation in the figure's space, standing upright. */ rest: THREE.Quaternion }
export interface GaitTable { samples: number; bones: string[]; /** samples x bones x 4, local. */ turns: Float32Array; /** samples x 3. */ hips: Float32Array; period: number; pace: number }

const DEG = Math.PI / 180, SAMPLES = 64, STANCE = 0.62, /** Share of the stride by which the heel lands ahead of the hips. */ AHEAD = 0.25, /** Degrees the hand turns about the forearm from the build's rest, where the palm looks ahead. */ PALM = 15;
const mod = (x: number): number => x - Math.floor(x);
/** A closed curve through its points: Catmull-Rom over uneven steps, `[cycle, value]` in order from 0 to below 1. */
export function closed(points: readonly (readonly [number, number])[], cycle: number): number {
  const c = mod(cycle), n = points.length;
  let i = n - 1;
  while (i > 0 && points[i][0] > c) i--;
  const p = (k: number): [number, number] => { const turn = Math.floor(k / n), q = points[k - turn * n]; return [q[0] + turn, q[1]]; };
  const [x0, y0] = p(i - 1), [x1, y1] = p(i), [x2, y2] = p(i + 1), [x3, y3] = p(i + 2), h = x2 - x1, t = (c - x1) / h;
  const m1 = (y2 - y0) / (x2 - x0) * h, m2 = (y3 - y1) / (x3 - x1) * h, t2 = t * t, t3 = t2 * t;
  return (2 * t3 - 3 * t2 + 1) * y1 + (t3 - 2 * t2 + t) * m1 + (3 * t2 - 2 * t3) * y2 + (t3 - t2) * m2;
}
/** Degrees the sole is tipped, toes down positive, from that foot's heel strike. Flat from 8 to 34 % of the cycle, then the heel rises over the ball; toes leave at 62 %. */
const FOOT: readonly (readonly [number, number])[] = [[0, -20], [0.035, -10], [0.08, 0], [0.12, 0], [0.22, 0], [0.32, 0], [0.38, 2.5], [0.46, 14], [0.54, 32], [0.62, 52], [0.69, 50], [0.77, 24], [0.85, -4], [0.93, -19]];
/** Degrees the upper arm swings, forward positive, from the heel strike of the foot on the same side: furthest back there, furthest forward half a cycle on. */
const ARM: readonly (readonly [number, number])[] = [[0, -21], [0.12, -17], [0.28, -2], [0.42, 12], [0.52, 15], [0.64, 11], [0.8, -5], [0.92, -18]];
const ELBOW: readonly (readonly [number, number])[] = [[0, 2], [0.15, 1], [0.3, 6], [0.45, 18], [0.55, 21], [0.7, 13], [0.88, 4]];

const V = (x = 0, y = 0, z = 0): THREE.Vector3 => new THREE.Vector3(x, y, z);
const about = (x: number, y: number, z: number): THREE.Quaternion => new THREE.Quaternion().setFromEuler(new THREE.Euler(x * DEG, y * DEG, z * DEG, 'YXZ'));

interface Foot { hip: number; knee: number; ankle: number; ball: number; /** From the ankle, sole flat. */ heel: THREE.Vector3; tip: THREE.Vector3; sole: number; sign: number }

/** Works a cycle out for a skeleton. `soles` are points of the shoes in the upright pose, by side. */
export function bakeGait(bones: GaitBone[], soles: Record<'Left' | 'Right', THREE.Vector3[]>, style: GaitStyle): GaitTable {
  const index = new Map(bones.map((b, i) => [b.name, i])), at = (name: string): number => { const i = index.get(name); if (i === undefined) throw new Error(`gait: no bone ${name}`); return i; };
  const place = bones.map(() => V()), rest = bones.map(b => b.rest);
  bones.forEach((b, i) => { if (b.parent >= 0) place[i].copy(b.at).applyQuaternion(rest[b.parent]).add(place[b.parent]); else place[i].copy(b.at); });
  const hips = at('Hips'), feet: Foot[] = (['Right', 'Left'] as const).map((side, k) => {
    const ankle = at(`${side}Foot`), ball = at(`${side}ToeBase`), a = place[ankle], points = soles[side], low = Math.min(...points.map(p => p.y));
    const back = Math.min(...points.map(p => p.z)), y = low - a.y;
    return { hip: at(`${side}UpLeg`), knee: at(`${side}Leg`), ankle, ball, heel: V(0, y, back + 0.012 - a.z), tip: V(0, y, place[ball].z + 0.018 - a.z), sole: y, sign: k ? 1 : -1 };
  });
  const { stride: L } = style;

  /** Ankle, tip of the sole (degrees) and bend of the toes for a foot at its own point of the cycle. The floor is y 0. `more` lifts the heel further over the ball. */
  const footAt = (f: Foot, c: number, more = 0): { ankle: THREE.Vector3; tip: number; toes: number } => {
    c = mod(c);
    if (L === 0) return { ankle: V(f.sign * style.width / 2, -f.heel.y, 0), tip: 0, toes: 0 };
    const tip = closed(FOOT, c) + more, pivot = tip > 0 ? f.tip : f.heel, turned = pivot.clone().negate().applyAxisAngle(V(1), tip * DEG);
    // Where the flat sole's ankle would be: carried back with the floor while the foot stands, then brought forward with the same pace at both ends.
    const flat = (u: number): number => L * (AHEAD - u);
    let z = flat(c), lift = 0;
    if (c > STANCE) {
      const t = (c - STANCE) / (1 - STANCE), h = 1 - STANCE, a = flat(STANCE), b = flat(0), m = -L * h * 0.6, t2 = t * t, t3 = t2 * t;
      z = (2 * t3 - 3 * t2 + 1) * a + (t3 - 2 * t2 + t) * m + (3 * t2 - 2 * t3) * b + (t3 - t2) * m;
      lift = 0.03 * Math.sin(Math.PI * t) ** 2;
    }
    // A shoe's nose reaches past the point it rolls over, and would dip into the floor just after the toes leave it.
    if (c > 0.52 && c < 0.84) lift += 0.016 * Math.sin((c - 0.52) / 0.32 * Math.PI) ** 2;
    return { ankle: V(f.sign * style.width / 2, turned.y + lift, z + pivot.z + turned.z), tip, toes: tip > 0 ? Math.min(tip, 58) * (c <= STANCE ? 1 : Math.max(0, 1 - (c - STANCE) / 0.14)) : 0 };
  };

  // Pelvis: turned towards the foot in front, dropped a little on the side that swings, over the foot that carries.
  const half = 2 * Math.PI, pelvis = (c: number): { turn: THREE.Quaternion; x: number; y: number; yaw: number; roll: number } => {
    const yaw = 4.6 * style.hips * Math.cos(half * c), roll = -3.4 * style.hips * Math.sin(half * (c - 0.02));   // right foot in front at 0: the right side leads, which is a turn to the left
    return { turn: about(3 + style.lean * 0.3, yaw, roll), x: -0.019 * style.hips * Math.sin(half * (c - 0.03)), y: -0.025 * (L / 1.35) * Math.cos(2 * half * (c - 0.03)), yaw, roll };
  };
  const long = feet.map(f => [place[f.hip].distanceTo(place[f.knee]), place[f.knee].distanceTo(place[f.ankle])]);
  const socket = (f: Foot, p: ReturnType<typeof pelvis>, height: number): THREE.Vector3 => place[f.hip].clone().sub(place[hips]).applyQuaternion(p.turn).add(V(p.x, height + p.y, -0.012));
  // The pelvis rides as high as the leg in front allows: no knee ever locks. The leg behind follows it by lifting the heel, as a calf does, and one in the air by bending.
  let height = Infinity;
  for (let i = 0; i < SAMPLES; i++) {
    const c = i / SAMPLES, p = pelvis(c);
    feet.forEach((f, k) => {
      const own = mod(c + (k ? 0.5 : 0));
      if (own > 0.4 && own < 0.98) return;
      const s = socket(f, p, 0), { ankle } = footAt(f, own), reach = (long[k][0] + long[k][1]) * (own > 0.06 && own < 0.34 ? 0.988 : 0.996), level = Math.hypot(ankle.x - s.x, ankle.z - s.z);
      height = Math.min(height, ankle.y - s.y + Math.sqrt(Math.max(0, reach * reach - level * level)));
    });
  }
  const reached = (f: Foot, own: number, s: THREE.Vector3, k: number): ReturnType<typeof footAt> => {
    const reach = (long[k][0] + long[k][1]) * 0.994;
    let foot = footAt(f, own);
    for (let more = 1; more <= 40 && mod(own) > 0.3 && mod(own) < 0.8 && foot.ankle.distanceTo(s) > reach; more++) foot = footAt(f, own, more);
    const way = foot.ankle.clone().sub(s);
    if (way.length() > reach) foot.ankle.copy(s).addScaledVector(way, reach / way.length());
    return foot;
  };

  const n = bones.length, turns = new Float32Array(SAMPLES * n * 4), hipsAt = new Float32Array(SAMPLES * 3), world = bones.map(() => new THREE.Quaternion()), Q = new THREE.Quaternion();
  for (let i = 0; i < SAMPLES; i++) {
    const c = i / SAMPLES, p = pelvis(c), turn = new Map<number, THREE.Quaternion>([[hips, p.turn]]);
    feet.forEach((f, k) => {
      const s = socket(f, p, height), { ankle, tip, toes } = reached(f, c + (k ? 0.5 : 0), s, k), [a, b] = long[k], out = f.sign * style.toeOut;
      const way = ankle.clone().sub(s), d = Math.min(way.length(), (a + b) * 0.9995), bend = Math.acos(Math.min(1, (a * a + d * d - b * b) / (2 * a * d)));
      way.normalize();
      const front = V(Math.sin(out * DEG * 0.6), 0, 1), pole = front.addScaledVector(way, -front.dot(way)).normalize();
      const knee = s.clone().addScaledVector(way, a * Math.cos(bend)).addScaledVector(pole, a * Math.sin(bend));
      // A bone goes from its upright direction to the new one by the shortest turn, on top of the turn-out.
      const aim = (from: number, to: number, end: THREE.Vector3, start: THREE.Vector3): THREE.Quaternion => {
        const yaw = about(0, out * 0.6, 0), was = place[to].clone().sub(place[from]).normalize().applyQuaternion(yaw);
        return new THREE.Quaternion().setFromUnitVectors(was, end.clone().sub(start).normalize()).multiply(yaw);
      };
      turn.set(f.hip, aim(f.hip, f.knee, knee, s)); turn.set(f.knee, aim(f.knee, f.ankle, ankle, knee));
      turn.set(f.ankle, about(0, out, 0).multiply(about(tip, 0, 0)));
      turn.set(f.ball, about(0, out, 0).multiply(about(tip - toes, 0, 0)));
    });
    // The trunk undoes the pelvis by the waist and goes a little past it at the shoulders; the head stays with the way they walk.
    const { yaw, roll } = p, nod = 0.9 * Math.cos(2 * half * (c - 0.08));
    const trunk = [[0.45, 0.35], [-0.1, -0.05], [-0.75, -0.3]] as const, up = [0.35, 0.7, 1];
    ['Spine', 'Spine1', 'Spine2'].forEach((name, k) => turn.set(at(name), about(style.lean * up[k] + style.stoop * (k === 2 ? 0.55 : k === 1 ? 0.25 : 0) + nod * 0.5, yaw * trunk[k][0], roll * trunk[k][1])));
    turn.set(at('Neck'), about(style.lean * 0.6 + style.stoop * 0.8, -yaw * 0.25, -roll * 0.1));
    turn.set(at('Head'), about(style.stoop * 0.15 - nod * 0.3, 0, 0));
    const chest = turn.get(at('Spine2'))!;
    (['Right', 'Left'] as const).forEach((side, k) => {
      const sign = k ? 1 : -1, own = c + (k ? 0.5 : 0), swing = closed(ARM, own - 0.02) * style.arms, bend = style.elbow + closed(ELBOW, own - 0.05) * (0.4 + 0.6 * style.arms);
      if (index.has(`${side}Shoulder`)) turn.set(at(`${side}Shoulder`), chest.clone().multiply(about(0, sign * swing * 0.1, 0)));
      // Rest is an A pose: the arm is brought to hang first, then swung.
      const arm = at(`${side}Arm`), fore = at(`${side}ForeArm`), hand = at(`${side}Hand`), knuckle = at(`${side}HandMiddle1`);
      const hang = (from: number, to: number, x: number): THREE.Quaternion => new THREE.Quaternion().setFromUnitVectors(place[to].clone().sub(place[from]).normalize(), V(sign * Math.sin(x * DEG), -Math.cos(x * DEG), 0));
      const swung = about(-swing + 3, 0, 0).premultiply(about(0, -yaw * 0.3, 0)), rolled = (degrees: number): THREE.Quaternion => about(0, -sign * degrees, 0);
      turn.set(arm, swung.clone().multiply(hang(arm, fore, style.off)));
      // Forward the forearm comes in across the body a little. It turns the palm to the thigh; the hand hangs in line with it, trails its swing and droops a little.
      const low = swung.clone().multiply(about(-bend, -sign * (4 + Math.max(0, swing) * 0.35), 0)), trail = (closed(ARM, own - 0.02) - closed(ARM, own - 0.09)) * 0.5 * style.arms;
      turn.set(fore, low.clone().multiply(rolled(PALM * 0.45)).multiply(hang(fore, hand, 1.5)));
      turn.set(hand, low.clone().multiply(about(trail + 5, 0, -sign * 3)).multiply(rolled(PALM)).multiply(hang(hand, knuckle, 0)));
    });
    bones.forEach((b, j) => {
      const t = turn.get(j), parent = b.parent;
      if (t) world[j].copy(t).multiply(b.rest);
      else if (parent >= 0) world[j].copy(world[parent]).multiply(Q.copy(rest[parent]).invert()).multiply(b.rest);
      else world[j].copy(b.rest);
      const local = parent >= 0 ? Q.copy(world[parent]).invert().multiply(world[j]) : Q.copy(world[j]), o = (i * n + j) * 4;
      // Neighbouring rows on the same side of the sphere, so that a mix of two is a turn between them.
      const s = i && local.x * turns[o - n * 4] + local.y * turns[o - n * 4 + 1] + local.z * turns[o - n * 4 + 2] + local.w * turns[o - n * 4 + 3] < 0 ? -1 : 1;
      turns[o] = local.x * s; turns[o + 1] = local.y * s; turns[o + 2] = local.z * s; turns[o + 3] = local.w * s;
    });
    hipsAt.set([p.x, height + p.y, 0], i * 3);
  }
  return { samples: SAMPLES, bones: bones.map(b => b.name), turns, hips: hipsAt, period: style.period, pace: L / style.period };
}

/** Sets local turns and the place of the hips for a point of the cycle. `free` bones (fingers) are left as they are. */
export function readGait(table: GaitTable, cycle: number, bones: (THREE.Object3D | undefined)[]): void {
  const x = mod(cycle) * table.samples, i = Math.floor(x) % table.samples, k = (i + 1) % table.samples, t = x - Math.floor(x), n = bones.length, { turns: q, hips } = table;
  for (let j = 0; j < n; j++) {
    const bone = bones[j];
    if (!bone) continue;
    const a = (i * n + j) * 4, b = (k * n + j) * 4, s = q[a] * q[b] + q[a + 1] * q[b + 1] + q[a + 2] * q[b + 2] + q[a + 3] * q[b + 3] < 0 ? -t : t, r = 1 - t;
    bone.quaternion.set(q[a] * r + q[b] * s, q[a + 1] * r + q[b + 1] * s, q[a + 2] * r + q[b + 2] * s, q[a + 3] * r + q[b + 3] * s).normalize();
    if (table.bones[j] === 'Hips') bone.position.set(hips[i * 3] * r + hips[k * 3] * t, hips[i * 3 + 1] * r + hips[k * 3 + 1] * t, hips[i * 3 + 2] * r + hips[k * 3 + 2] * t);
  }
}

const drawn = (n: number): number => { const x = Math.sin(n * 127.1 + 311.7) * 43758.5453; return (x - Math.floor(x)) * 2 - 1; };
/** How somebody walks: from height and age, a dress, and what is drawn from the id, so that no two people in a street keep step. `own` overrides. */
export function styleOf(id: string, who: { height: number; age: number; dress: boolean; female: boolean }, own: Partial<GaitStyle> = {}): GaitStyle {
  const seed = [...id].reduce((s, l, i) => s + l.charCodeAt(0) * (i + 3), 0) % 997, k = who.height / 1.72, old = Math.min(1, Math.max(0, (who.age - 50) / 30));
  return {
    stride: 1.32 * k * (1 - 0.18 * old) * (who.dress ? 0.93 : 1) * (1 + 0.035 * drawn(seed)),
    period: 1.09 * Math.sqrt(k) * (1 + 0.05 * old) * (1 + 0.035 * drawn(seed + 1)),
    width: (who.female ? 0.085 : 0.105) * k * (1 + 0.25 * old), toeOut: (who.female ? 3 : 6) + 2 * drawn(seed + 2) + 2 * old,
    arms: (1 - 0.3 * old) * (1 + 0.15 * drawn(seed + 3)), hips: (who.female ? 1.15 : 0.85) * (1 - 0.25 * old),
    lean: 2 + 0.8 * drawn(seed + 4) + 1.5 * old, stoop: 7 * old, off: who.female ? 7 : 8, elbow: 13 + 3 * drawn(seed + 5), ...own
  };
}

/** `grip` 2: a hand closed round somebody's wrist, which is three times as thick as a handrail. Bends in degrees, finger by finger, and the thumb's ways (forward, into the palm, out) round the other side. */
export const CLASP = {
  Index: [33, 36, 18], Middle: [31, 36, 19], Ring: [20, 31, 15], Pinky: [8, 16, 14],
  thumb: [[0.90, 0.65, -0.37], [0.50, 0.45, -0.58]] as [number, number, number][], tip: 12
};

/**
 * Hands at ease: the fingers lie side by side and close towards the palm, each a little more than the last; the thumb rests along the index finger. The models
 * are built with spread hands, so each bone is brought to a direction of the hand's own, whatever it was. Local turns by bone name for one hand, from the bones' places and
 * orientations in any pose of the hand. `grip` 0 to 1 closes the hand round something as thick as a handrail; 2 is `CLASP`.
 */
export function easeHand(side: 'Left' | 'Right', at: (bone: string) => THREE.Vector3 | undefined, world: (bone: string) => THREE.Quaternion, parentOf: (bone: string) => string, grip = 0): Map<string, THREE.Quaternion> {
  const out = new Map<string, THREE.Quaternion>(), hand = at(`${side}Hand`), index = at(`${side}HandIndex1`), little = at(`${side}HandPinky1`), middle = at(`${side}HandMiddle1`), thumb = at(`${side}HandThumb3`) ?? at(`${side}HandThumb2`);
  if (!hand || !index || !little || !middle || !thumb) return out;
  const along = middle.clone().sub(hand).normalize(), across = little.clone().sub(index), palm = new THREE.Vector3();
  across.addScaledVector(along, -across.dot(along)).normalize();
  palm.crossVectors(along, across).normalize();
  if (palm.dot(thumb.clone().sub(hand)) < 0) palm.negate();
  const curl = new THREE.Vector3().crossVectors(along, palm).normalize();          // turns the fingers' way into the palm's
  const turned = new Map<string, THREE.Quaternion>();
  const set = (name: string, total: THREE.Quaternion): void => {
    const now = total.clone().multiply(world(name)), parent = parentOf(name);
    turned.set(name, now);
    out.set(name, (turned.get(parent) ?? world(parent)).clone().invert().multiply(now));
  };
  /** The turn that brings a bone from its own direction to `to`, or `share` of the way. */
  const bring = (name: string, next: string, to: THREE.Vector3, share = 1): THREE.Quaternion => {
    const q = new THREE.Quaternion().setFromUnitVectors(at(next)!.clone().sub(at(name)!).normalize(), to.clone().normalize());
    return share < 1 ? new THREE.Quaternion().slerp(q, share) : q;
  };
  const bent = (degrees: number): THREE.Quaternion => new THREE.Quaternion().setFromAxisAngle(curl, degrees * DEG);
  // At rest fingers lie against one another: each leans to the middle one until their last joints stand a finger's width apart.
  const far = at(`${side}HandMiddle2`), end = at(`${side}HandMiddle3`), width = far && end ? 0.285 * (middle.distanceTo(far) + far.distanceTo(end)) : 0.2 * middle.distanceTo(hand);
  // The finger's place counted from the middle one, and its bend in degrees at the knuckle, the middle and the last joint.
  ([['Index', -1, 13, 22, 12], ['Middle', 0, 18, 27, 15], ['Ring', 1, 22, 31, 17], ['Pinky', 2, 25, 33, 18]] as const).forEach(([finger, beside, open1, open2, open3]) => {
    const [first, second, last] = grip === 2 ? CLASP[finger] as [number, number, number] : [open1 + (58 - open1) * grip, open2 + (84 - open2) * grip, open3 + (46 - open3) * grip];
    const [a, b, c] = [1, 2, 3].map(joint => `${side}Hand${finger}${joint}`);
    if (!at(a) || !at(b) || !at(c)) return;
    const root = at(a)!, reach = root.distanceTo(at(b)!) + at(b)!.distanceTo(at(c)!), off = root.clone().sub(middle).dot(across);
    const fan = Math.asin(THREE.MathUtils.clamp((beside * width * (beside > 1 ? 0.95 : 1) - off) / reach, -0.28, 0.28)) / DEG;
    const way = along.clone().multiplyScalar(Math.cos(fan * DEG)).addScaledVector(across, Math.sin(fan * DEG));
    set(a, bring(a, b, way.clone().applyQuaternion(bent(first))));
    const middlePart = bring(b, c, way.clone().applyQuaternion(bent(first + second)));
    set(b, middlePart);
    set(c, bent(last).multiply(middlePart));
  });
  const [a, b, c] = [1, 2, 3].map(joint => `${side}HandThumb${joint}`);
  if (at(a) && at(b) && at(c)) {
    const way = (forward: number, inward: number, out: number): THREE.Vector3 => along.clone().multiplyScalar(forward).addScaledVector(palm, inward).addScaledVector(across, -out);
    // Closing, the thumb comes down beside the palm and lies over the fingers' middle joints, its tip turned in to them.
    if (grip === 2) {
      const [near, far] = CLASP.thumb, second = bring(b, c, way(...far!));
      set(a, bring(a, b, way(...near!)));
      set(b, second);
      set(c, bent(CLASP.tip).multiply(second));
      return out;
    }
    set(a, bring(a, b, way(0.8 + 0.02 * grip, 0.42 + 0.16 * grip, 0.42 - 0.34 * grip), 0.75 + 0.2 * grip));
    const second = bring(b, c, way(0.93 - 0.05 * grip, 0.34 - 0.24 * grip, 0.1 - 0.45 * grip), 0.85 + 0.1 * grip);
    set(b, second);
    set(c, bent(8 - 40 * grip).multiply(second));
  }
  return out;
}

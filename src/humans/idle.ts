/**
 * What people do while they do nothing (docs/specs/human-characters-spec.md section 10): breath, a shift of weight, a glance, a blink, a finger. Every movement is a pure
 * function of the simulation clock, so a paused or rewound scene shows the same instant again, and each figure has its own periods, so no two ever move together.
 * Angles are radians about the figure's axes (x nods forward, y turns to its left, z tips to its right), amplitudes at most a few degrees: the shipped pose stays the pose.
 */
import type { Vector3 } from 'three';
import type { HumanId } from './hero';

export interface IdleState {
  turns: { bone: string; x: number; y: number; z: number }[];
  lift: Vector3; blink: number;
  /** 0 empty, 1 full: the shape of the ribs (the `breath` shape of skin and clothes). */ breath: number; gaze: [number, number]; pupil: number;
  /** The small jumps the gaze makes about what it rests on. */ fixation?: [number, number];
  /** Expressions, 0 to 1; a brow below 0 is drawn down. Only faces with the shapes show them (scripts/assets/humans/face-looks.py). */ smile?: number; brow?: number;
}
const DEG = Math.PI / 180;
const fract = (x: number): number => x - Math.floor(x);
const hash = (n: number): number => fract(Math.sin(n * 127.1 + 311.7) * 43758.5453);
const ease = (x: number): number => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };

/** Breathing: in over 40 % of the cycle, out over the rest with a short pause. 0 empty, 1 full. */
export function breath(t: number, period: number, phase: number): number {
  const p = fract(t / period + phase);
  return p < 0.4 ? ease(p / 0.4) : p < 0.88 ? 1 - ease((p - 0.4) / 0.48) : 0;
}

/** Holds a value drawn per interval and moves to the next over `move` seconds: how a head or a gaze travels, in steps with rests between them. `values` are visited in an order drawn from the seed. */
export function stepped(t: number, interval: number, move: number, seed: number, value: (k: number) => number): number {
  const x = t / interval, k = Math.floor(x);
  // the step starts at a place in the interval that differs each time
  const start = (0.15 + 0.6 * hash(k + seed * 3.7)) * interval, local = (x - k) * interval;
  return value(k - 1) + (value(k) - value(k - 1)) * ease((local - start) / move);
}

/** Lids: closed for a tenth of a second, 2 to 7 seconds apart, sometimes twice. */
export function blink(t: number, seed: number): number {
  const interval = 4.3, k = Math.floor(t / interval);
  let shut = 0;
  for (const j of [k - 1, k]) {
    const at = (j + 0.05 + 0.85 * hash(j + seed)) * interval;
    const one = (u: number): number => u < 0 || u > 0.27 ? 0 : u < 0.075 ? ease(u / 0.075) : u < 0.11 ? 1 : 1 - ease((u - 0.11) / 0.16);
    shut = Math.max(shut, one(t - at), hash(j + seed + 50) > 0.82 ? one(t - at - 0.36) : 0);
  }
  return shut;
}
const sway = (t: number, period: number, seed: number): number => 0.62 * Math.sin(2 * Math.PI * (t / period + hash(seed))) + 0.38 * Math.sin(2 * Math.PI * (t / (period * 0.618) + hash(seed + 1)));

/** The chest fills and the shoulders ride up with it; the head stays level. */
function breathe(state: IdleState, b: number, depth: number): void {
  state.breath = b * depth;
  state.turns.push({ bone: 'Spine1', x: -0.35 * DEG * b * depth, y: 0, z: 0 }, { bone: 'Spine2', x: -0.3 * DEG * b * depth, y: 0, z: 0 }, { bone: 'Neck', x: 0.6 * DEG * b * depth, y: 0, z: 0 },
    { bone: 'LeftShoulder', x: 0, y: 0, z: 1.1 * DEG * b * depth }, { bone: 'RightShoulder', x: 0, y: 0, z: -1.1 * DEG * b * depth },
    { bone: 'LeftArm', x: 0, y: 0, z: -1.1 * DEG * b * depth }, { bone: 'RightArm', x: 0, y: 0, z: 1.1 * DEG * b * depth });
}
function fingers(state: IdleState, side: 'Left' | 'Right', t: number, seed: number, degrees: number): void {
  ['Index', 'Middle', 'Ring', 'Pinky'].forEach((finger, i) => {
    const a = degrees * DEG * stepped(t, 5.2 + i * 1.3, 0.7, seed + i, k => hash(k * 1.7 + seed + i * 11) - 0.5);
    state.turns.push({ bone: `${side}Hand${finger}2`, x: a, y: 0, z: 0 });
  });
}
/** Standing: the trunk drifts over feet that stay where they are (the legs turn back by what the pelvis turned). */
function stand(state: IdleState, t: number, seed: number, amount: number): void {
  const side = sway(t, 9.7, seed) * 0.55 * DEG * amount, fore = sway(t, 7.3, seed + 5) * 0.35 * DEG * amount;
  // A turn of the leg about its foot moves the hips; the pelvis is carried along and kept level.
  const reach = 0.9;
  state.lift.set(-side * reach, 0, fore * reach);
  for (const leg of ['LeftUpLeg', 'RightUpLeg']) state.turns.push({ bone: leg, x: fore, y: 0, z: side });
  for (const foot of ['LeftFoot', 'RightFoot']) state.turns.push({ bone: foot, x: -fore, y: 0, z: -side });
  state.turns.push({ bone: 'Spine', x: fore * 0.6, y: 0, z: -side * 0.8 });
}
/** What the face does by itself: mostly at rest, now and then a thought that lifts the brows or a smile that comes and goes. */
function feel(state: IdleState, t: number, seed: number, smiles = [0.06, 0.12, 0.05, 0.2, 0.62, 0.1]): void {
  const brows = [0, 0.05, 0, 0.5, -0.12, 0.1];
  state.smile = stepped(t, 6.7, 0.8, seed + 17, k => smiles[Math.floor(hash(k * 0.61 + seed) * smiles.length)]);
  state.brow = stepped(t, 3.9, 0.3, seed + 23, k => brows[Math.floor(hash(k * 0.83 + seed + 4) * brows.length)]);
}
/** Where the head and the eyes go: the eyes lead, the head follows with a part of the way. `targets` in degrees, up and to the figure's left. */
function look(state: IdleState, t: number, seed: number, interval: number, targets: readonly (readonly [yaw: number, pitch: number])[], share: number): void {
  const pick = (k: number): readonly [number, number] => targets[Math.floor(hash(k * 0.73 + seed) * targets.length)];
  const eyeYaw = stepped(t, interval, 0.09, seed, k => pick(k)[0]), eyePitch = stepped(t, interval, 0.09, seed, k => pick(k)[1]);
  const headYaw = stepped(t - 0.12, interval, 0.75, seed, k => pick(k)[0]) * share, headPitch = stepped(t - 0.12, interval, 0.75, seed, k => pick(k)[1]) * share;
  const drift = 0.5 * DEG * sway(t, 11.3, seed + 9);
  state.turns.push({ bone: 'Neck', x: -headPitch * 0.4, y: headYaw * 0.4, z: 0 }, { bone: 'Head', x: -headPitch * 0.6 + drift, y: headYaw * 0.6, z: drift * 0.6 });
  // Small jumps of fixation a few times a second keep the eyes alive.
  const jitter = (n: number): number => (hash(Math.floor(t * 1.9 + hash(n)) + seed + n) - 0.5) * 1.1 * DEG;
  state.fixation = [jitter(3) * 0.6, jitter(8) * 0.6];
  state.gaze = [eyeYaw - headYaw + jitter(3), eyePitch - headPitch + jitter(8)];
  feel(state, t, seed);
}

const d = (yaw: number, pitch: number): readonly [number, number] => [yaw * DEG, pitch * DEG];
/** A person a resident rig drives (the shuttle's passengers, the Lantern's crew): the rig moves them, this keeps breath, eyes and blinking. */
const carried = (seed: number, period: number) => (t: number, state: IdleState): void => {
  breathe(state, breath(t, period, fract(seed * 0.137)), 0.85);
  look(state, t, seed, period * 0.9, [d(0, -2), d(-5, -5), d(4, -3), d(0, 1), d(7, 2)], 0.25);
  state.blink = blink(t, seed);
};

type Idle = (t: number, state: IdleState) => void;
/** Somebody who stands and looks about: for a person without an idle of their own. Everything that differs from one to the next is drawn from the id. */
const standing = (seed: number): Idle => (t, state) => {
  breathe(state, breath(t, 3.9 + 1.3 * hash(seed), hash(seed + 1)), 0.9);
  stand(state, t, seed, 0.9);
  look(state, t, seed + 7, 4 + 2 * hash(seed + 2), [d(0, 0), d(-6, -1), d(5, -2), d(2, 2), d(hash(seed + 3) < 0.5 ? -15 : 15, 1)], 0.5);
  fingers(state, 'Left', t, seed + 13, 8);
  fingers(state, 'Right', t, seed + 29, 8);
  state.blink = blink(t, seed + 3);
};
/** The idle of a person: their own, or the standing one. */
export function idleOf(id: HumanId): Idle {
  return IDLES[id] ?? standing([...id].reduce((sum, letter, i) => sum + letter.charCodeAt(0) * (i + 3), 0) % 997);
}

export const IDLES: Partial<Record<HumanId, Idle>> = {
  'beach-guest'(t, state) {
    breathe(state, breath(t, 4.4, 0.41), 0.95);
    stand(state, t, 61, 0.8);
    // Whoever comes from the promenade, and only now and then the parasols or the water. Her hands hold the cover-up: they stay as they are.
    look(state, t, 67, 5.1, [d(0, 0), d(1, 1), d(-1, 0), d(2, -1), d(0, 1), d(-13, 0), d(11, -1)], 0.45);
    feel(state, t, 67, [0.55, 0.75, 0.62, 0.85, 0.7, 0.45]);
    state.blink = blink(t, 74);
  },
  lookout(t, state) {
    breathe(state, breath(t, 4.7, 0.13), 1);
    stand(state, t, 2, 1);
    // mostly her face, sometimes the water behind her
    look(state, t, 17, 5.3, [d(-6, 5), d(-8, 6), d(-5, 4), d(-7, 5), d(14, 0)], 0.45);
    fingers(state, 'Right', t, 31, 9);
    state.blink = blink(t, 4);
  },
  companion(t, state) {
    breathe(state, breath(t, 3.9, 0.61), 0.85);
    stand(state, t, 41, 1.15);
    look(state, t, 73, 4.1, [d(5, -6), d(7, -7), d(4, -5), d(6, -4), d(-12, 2)], 0.5);
    fingers(state, 'Right', t, 59, 10);
    state.blink = blink(t, 29);
  },
  'sunbather-knee'(t, state) {
    const b = breath(t, 5.6, 0.37);
    state.breath = b;
    look(state, t, 101, 7.9, [d(3, 3), d(0, 4), d(5, 2), d(-9, 6)], 0.6);
    fingers(state, 'Left', t, 83, 12);
    state.blink = Math.max(blink(t, 57), 0.23);       // eyes narrowed against the bright sky
  },
  // The tower's people (Constant Bearing). Osei and Marchetti are driven by the film's rig (src/humans/hero-rig.ts), which keeps only breath, blink and gaze from here.
  osei(t, state) {
    breathe(state, breath(t, 4.4, 0.21), 0.9);
    look(state, t, 13, 3.1, [d(0, -4), d(-6, -6), d(4, -3), d(0, 2)], 0.3);
    state.blink = blink(t, 11);
  },
  marchetti(t, state) {
    breathe(state, breath(t, 5.1, 0.47), 0.8);
    look(state, t, 37, 4.6, [d(0, -5), d(-4, -7), d(3, -2)], 0.3);
    state.blink = blink(t, 23);
  },
  'tower-watch'(t, state) {
    breathe(state, breath(t, 4.2, 0.83), 0.9);
    // her own display, now and then out of the window
    look(state, t, 61, 4.4, [d(0, -3), d(-4, -5), d(3, -4), d(0, -2), d(-10, 6)], 0.5);
    fingers(state, 'Right', t, 67, 8);
    fingers(state, 'Left', t, 71, 6);
    state.blink = blink(t, 43);
  },
  // The pedal glider's pilot (docs/specs/pedal-glider-spec.md): her legs are driven round the crank by src/glider-view.ts; working breath, eyes ahead and down to the panel now and then.
  'pedal-pilot'(t, state) {
    breathe(state, breath(t, 2.6, 0.31), 1.2);
    look(state, t, 29, 3.4, [d(0, 0), d(-6, -2), d(0, -14), d(8, -1)], 0.4);
    state.blink = blink(t, 31);
  },
  // The sailboat's helmsman (docs/specs/sailboat-spec.md): eyes up the sail to the telltales and the masthead, ahead to the water, a glance to windward; easy breath.
  sailor(t, state) {
    breathe(state, breath(t, 3.4, 0.27), 1.0);
    look(state, t, 37, 3.0, [d(0, 0), d(-4, 10), d(6, 2), d(0, -4)], 0.5);
    state.blink = blink(t, 41);
  },
  // The balloon's crew (docs/specs/hot-air-balloon-spec.md): the pilot stands at the rail by the burner and looks up into the mouth and out for the wind; the passenger takes in the view.
  // Standing sway is small, so their hands stay on the rail.
  'balloon-pilot'(t, state) {
    breathe(state, breath(t, 4.9, 0.27), 0.9);
    stand(state, t, 83, 0.35);
    look(state, t, 91, 4.2, [d(-9, 4), d(0, 22), d(8, 2), d(-4, 26), d(18, 0)], 0.55);
    state.blink = blink(t, 61);
  },
  'balloon-guest'(t, state) {
    breathe(state, breath(t, 4.0, 0.58), 0.9);
    stand(state, t, 97, 0.35);
    look(state, t, 103, 5.6, [d(14, 3), d(26, 0), d(-6, 5), d(32, 6), d(8, 14)], 0.6);
    state.blink = blink(t, 74);
  },
  'shuttle-observer': carried(107, 4.3),
  'shuttle-observer-2': carried(119, 3.9),
  'shuttle-reader': carried(131, 5.2),
  'shuttle-glider': carried(143, 3.4),
  'lantern-medic': carried(155, 4.6),
  'lantern-suiting': carried(167, 3.6),
  'lantern-engineer': carried(179, 5.0),
  'lantern-galley-man': carried(191, 4.1),
  'lantern-galley-woman': carried(203, 4.4)
};

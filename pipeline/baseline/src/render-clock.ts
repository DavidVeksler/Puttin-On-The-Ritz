// The one clock (docs/41): every wall-clock read in src/ that can change a frame goes through `now()`. Live it is `performance.now()`; in
// render mode (`?render=1` on a dev server or a localhost preview, never the deployed site) it is a virtual time that only the render harness
// (src/render-mode.ts) moves, so a shot renders frame by frame with identical results on every re-render. `scripts/video/check-clock.mjs`
// fails the build-time QA if a raw wall-clock read appears outside this file and `scripts/video/clock-allowlist.json`.
//
// Live cost: `now()` is one branch on a constant; the other helpers are a branch each and are called on rare paths only.
import * as THREE from 'three';

function renderRequested(): boolean {
  if (typeof location === 'undefined' || typeof window === 'undefined') return false;
  if (new URLSearchParams(location.search).get('render') !== '1') return false;
  const dev = !!(import.meta as ImportMeta & { env?: { DEV?: boolean } }).env?.DEV;
  return dev || /^(localhost|127\.0\.0\.1|\[::1\])$/.test(location.hostname);
}

/** True for the whole page life when the page was opened with `?render=1` on a dev server or a localhost preview. */
export const RENDER_MODE = renderRequested();

/** Virtual time starts above zero: several modules treat a zero timestamp as "never ran". */
export const VIRTUAL_START_MS = 1000;
let virtualMs = VIRTUAL_START_MS;

/** Milliseconds: `performance.now()` live, the harness's virtual time in render mode. Use for anything that can change a frame. */
export function now(): number {
  return RENDER_MODE ? virtualMs : performance.now();
}

/** Real milliseconds, always. Only for measurements and for time-slicing work whose result does not depend on where it is sliced. */
let untrackedFetchImpl: typeof fetch | null = null;
/** `fetch` that render mode does not count as pending work: the harness's own frame uploads (docs/44), which change nothing on screen. */
export function untrackedFetch(...args: Parameters<typeof fetch>): Promise<Response> {
  return (untrackedFetchImpl ?? window.fetch.bind(window))(...args);
}

export function wallNow(): number {
  return performance.now();
}

/** A `wallNow()` deadline `ms` from now for per-frame streaming budgets; Infinity in render mode ("finish everything this frame"). */
export function deadlineIn(ms: number): number {
  return RENDER_MODE ? Infinity : performance.now() + ms;
}

/** The main loop's cap on one frame's delta, seconds: 0.05 live (a stalled tab does not leap), none in render mode (the step is exact). */
export function frameDeltaCap(): number {
  return RENDER_MODE ? Infinity : 0.05;
}

/** `requestAnimationFrame` live; in render mode the harness calls the frame function itself, so this does nothing. */
export function requestFrame(callback: FrameRequestCallback): void {
  if (!RENDER_MODE) requestAnimationFrame(callback);
}

interface ClockTimer { at: number; order: number; callback: () => void }
const timers: ClockTimer[] = [];
let timerOrder = 0;

/** `setTimeout` for story logic that must follow the clock: live it is `window.setTimeout`; in render mode it fires when virtual time passes. */
export function clockTimeout(callback: () => void, ms: number): void {
  if (!RENDER_MODE) { window.setTimeout(callback, ms); return; }
  timers.push({ at: virtualMs + ms, order: timerOrder++, callback });
}

/**
 * `setInterval` that follows the clock: live it is `window.setInterval`; in render mode it repeats every `ms` of virtual time. Returns a
 * function that cancels it.
 */
export function clockInterval(callback: () => void, ms: number): () => void {
  if (!RENDER_MODE) {
    const id = window.setInterval(callback, ms);
    return () => window.clearInterval(id);
  }
  let cancelled = false;
  const arm = (): void => clockTimeout(() => { if (cancelled) return; callback(); arm(); }, Math.max(1, ms));
  arm();
  return () => { cancelled = true; };
}

/** mulberry32: a small, fast 32-bit PRNG; the same seed gives the same sequence in every browser. */
export function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** 32-bit FNV-1a of a string (stream names, shot ids to seeds). */
export function hashString(text: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return h >>> 0;
}

let randomSeed = 0x2545f491;
const randomStreams = new Map<string, () => number>();

/**
 * Randomness that a re-render repeats: live it returns `Math.random` itself (unchanged variation); in render mode a mulberry32 stream per
 * `name`, seeded from the shot (`renderClockControl.seedRandom`, called by `habitatRender.load`), so one consumer's draws never shift another's.
 */
export function randomStream(name: string): () => number {
  if (!RENDER_MODE) return Math.random;
  return () => {
    let stream = randomStreams.get(name);
    if (!stream) randomStreams.set(name, stream = mulberry32(hashString(name) ^ randomSeed));
    return stream();
  };
}

const framePending = new Map<string, number>();
const asyncPending = new Map<string, number>();

/** A subsystem wanted to do work this frame and put it off (a throttle, a kit still loading). No-op live. settle() waits until a frame has none. */
export function notePending(name: string): void {
  if (RENDER_MODE) framePending.set(name, (framePending.get(name) ?? 0) + 1);
}

function asyncStart(name: string): void { asyncPending.set(name, (asyncPending.get(name) ?? 0) + 1); }
function asyncEnd(name: string): void {
  const left = (asyncPending.get(name) ?? 1) - 1;
  if (left > 0) asyncPending.set(name, left); else asyncPending.delete(name);
}

/** Counts `promise` as pending work until it settles (render mode only; live it returns the promise untouched). */
export function trackPending<T>(promise: Promise<T>, name: string): Promise<T> {
  if (!RENDER_MODE) return promise;
  asyncStart(name);
  const end = (): void => asyncEnd(name);
  promise.then(end, end);
  return promise;
}

// Loads that start before the harness is installed must be counted from the start, so the wrappers go in here, at module evaluation (main.ts
// imports this module first). Render mode only.
if (RENDER_MODE) {
  const manager = THREE.DefaultLoadingManager;
  const itemStart = manager.itemStart.bind(manager), itemEnd = manager.itemEnd.bind(manager), itemError = manager.itemError.bind(manager);
  const open = new Map<string, number>();
  const close = (url: string): void => {
    const n = open.get(url) ?? 0;
    if (n <= 0) return;
    if (n === 1) open.delete(url); else open.set(url, n - 1);
    asyncEnd('loader');
  };
  manager.itemStart = url => { open.set(url, (open.get(url) ?? 0) + 1); asyncStart('loader'); itemStart(url); };
  manager.itemEnd = url => { close(url); itemEnd(url); };
  manager.itemError = url => { close(url); itemError(url); };
  const fetchRaw = window.fetch.bind(window);
  untrackedFetchImpl = fetchRaw;
  window.fetch = (...args: Parameters<typeof fetch>) => trackPending(fetchRaw(...args), 'fetch');
  for (const method of ['arrayBuffer', 'blob', 'json', 'text'] as const) {
    const raw = Response.prototype[method] as (this: Response) => Promise<unknown>;
    (Response.prototype as unknown as Record<string, unknown>)[method] = function (this: Response) { return trackPending(raw.call(this), 'fetch body'); };
  }
  if (typeof createImageBitmap === 'function') {
    const bitmapRaw = createImageBitmap as (...args: unknown[]) => Promise<ImageBitmap>;
    (window as unknown as { createImageBitmap: unknown }).createImageBitmap = (...args: unknown[]) => trackPending(bitmapRaw(...args), 'image decode');
  }
}

/** The harness side (src/render-mode.ts). Not for app code. */
export const renderClockControl = {
  /** Sets virtual time (absolute ms) and fires the clock timers that came due, in due order. */
  setTime(ms: number): void {
    virtualMs = ms;
    for (;;) {
      timers.sort((a, b) => a.at - b.at || a.order - b.order);
      if (!timers.length || timers[0].at > virtualMs) break;
      timers.shift()!.callback();
    }
  },
  time(): number { return virtualMs; },
  /** Reseeds every `randomStream` (the shot's seed); streams restart from their first draw. */
  seedRandom(seed: number): void { randomSeed = seed >>> 0; randomStreams.clear(); },
  /** The `notePending` tally since the last call, then cleared. */
  takeFramePending(): Record<string, number> {
    const out = Object.fromEntries(framePending);
    framePending.clear();
    return out;
  },
  asyncPending(): Record<string, number> { return Object.fromEntries(asyncPending); },
  timersPending(): number { return timers.length; }
};

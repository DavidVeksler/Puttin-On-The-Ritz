// Camera and timeline of the demo film. Only `vite build --mode film` includes this file.
// See docs/film.md. Everything is a function of the film's own time in seconds.
import { MathUtils, Vector3 } from "three";
import { beat, cast, stop } from "./show";
import spec from "../assets/human-characters.json";

// The first look reaches the front mark this long after the film starts.
export const LEAD = 13;
const ease = MathUtils.smootherstep,
  mix = MathUtils.lerp;
// Where the camera waits before each look: x, y, z and the height it looks at.
// The site keeps the first of these. The others are views a visitor finds by dragging.
const WAITS = [
  [0.025, 1.24, 3.6, 0.91],
  [-1.7, 1.05, 3.3, 0.93],
  [0.025, 1.24, 3.6, 0.91],
  [1.9, 1.5, 3.2, 0.9],
  [0.3, 0.62, 3.7, 1.0],
  [-1.2, 1.85, 3.7, 0.85],
];
const OPENING = [3.4, 2.7, 10.5, 1.9],
  CLOSING = [-2.6, 2.5, 9.5, 1.8];
const wait = (i) => (i < cast.length ? WAITS[i % WAITS.length] : CLOSING);

export function shotAt(film, camera, target = new Vector3()) {
  const clock = film - LEAD;
  const look = MathUtils.clamp(
    Math.floor((clock + beat - stop) / beat),
    0,
    cast.length - 1,
  );
  const t = clock - look * beat;
  const close = ease(t, -0.76, 1.05) * (1 - ease(t, 2.35, 3.84));
  const id = cast[look][0],
    height = spec.characters[spec.characters[id].actor || id].height;
  // The place to wait changes while the close-up hides it.
  let from = wait(t > 1.7 ? look + 1 : look);
  if (look === 0 && t < 1.7) {
    const k = ease(film, 0.5, LEAD - 1.2);
    from = OPENING.map((v, i) => mix(v, from[i], k));
  }
  if (from === CLOSING) {
    // Start from the usual place, then draw back as the last look leaves.
    const k = ease(t, 2.6, 17);
    from = WAITS[0].map((v, i) => mix(v, CLOSING[i], k));
  }
  target.set(0, mix(from[3], height - 0.2, close), mix(-0.57, -0.57, close));
  camera.position.set(
    mix(from[0], 0, close),
    mix(from[1], height - 0.12, close),
    mix(from[2], 0.34, close),
  );
  camera.lookAt(target);
  return { clock, look, close, focus: camera.position.distanceTo(target) };
}

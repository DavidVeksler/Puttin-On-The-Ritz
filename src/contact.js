import { Vector3 } from "three";

// The soles near the deck, for the shade right under them: heel and tip of each foot, in world metres.
// The shadow map is too coarse for the last centimetres. show.js writes them, the deck in environment.js reads them.
export const FEET = 8;
export const soles = Array.from({ length: FEET * 2 }, () => new Vector3());
let used = 0;
export function clearSoles() {
  used = 0;
  for (const p of soles) p.set(0, 99, 0);
}
/** The next free pair, or nothing when all are taken. */
export const nextSole = () =>
  used < FEET ? soles.slice(used * 2, used++ * 2 + 2) : undefined;

export const contactShader = /* glsl */ `
uniform vec3 uSoles[${FEET * 2}];
float underSoles(vec2 p) {
  float open = 1.;
  for (int i = 0; i < ${FEET}; i++) {
    vec3 a = uSoles[i * 2], b = uSoles[i * 2 + 1];
    if (a.y > 9.) continue;
    vec2 way = b.xz - a.xz, to = p - a.xz;
    float t = clamp(dot(to, way) / max(dot(way, way), 1e-5), 0., 1.), h = max(0., mix(a.y, b.y, t));
    // The higher the sole, the wider and the fainter.
    float d = length(to - way * t), wide = .058 + 1.1 * h;
    open *= 1. - .78 * (1. - smoothstep(.5 * wide, wide + .045, d)) / (1. + 900. * h * h);
  }
  return open;
}
`;

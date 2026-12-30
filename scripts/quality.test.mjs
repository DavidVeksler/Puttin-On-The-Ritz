// The render scale must settle: node scripts/quality.test.mjs
import assert from "node:assert/strict";
import { quality } from "../src/quality.js";
// `cost` gives the frame time for a scale. Frames wait for the display.
function run(cost, { limit = 22, refresh = 1000 / 60, seconds = 240 } = {}) {
  const q = quality({ limit }),
    changes = [];
  for (let t = 0; t < seconds * 1000;) {
    const ms = Math.ceil(cost(q.scale, t) / refresh - 1e-6) * refresh;
    t += ms;
    if (q.frame(ms)) changes.push([Math.round(t / 1000), q.scale]);
  }
  return { scale: q.scale, changes };
}
// Fast enough: never touched.
assert.deepEqual(run(() => 9).changes, []);
// Pixel bound: comes down, and tries to go back at ever longer intervals.
const bound = run((s) => 4 + 26 * s * s);
assert(bound.scale < 1 && bound.scale >= 0.6, JSON.stringify(bound));
assert(bound.changes.length <= 8, JSON.stringify(bound));
// CPU bound, or a display slower than the limit: full resolution stays.
assert.equal(run(() => 40).scale, 1);
assert.equal(run(() => 5, { refresh: 1000 / 32 }).scale, 1);
assert(run(() => 40).changes.length <= 8);
// A passing load does not cost resolution for good.
assert.equal(run((s, t) => (t < 20000 ? 5 + 25 * s * s : 6)).scale, 1);
// Tab switches are not slow frames.
const q = quality({ limit: 22 });
for (let i = 0; i < 400; i++) assert.equal(q.frame(i % 3 ? 16 : 4000), false);
console.log("render scale settles");

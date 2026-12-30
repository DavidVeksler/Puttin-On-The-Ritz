// The light bake's rays (blender/human_lib.py `occlusion`): Blender's Python casts one at a time, this casts them all in a few seconds, with the same answer.
//   node tools/open-sky.mjs <folder>      reads tris, points, normals, directions (float32) and args.json, writes sky (float32: value, mean direction)
import { readFileSync, writeFileSync } from 'node:fs';

const folder = process.argv[2], floats = name => { const b = readFileSync(`${folder}/${name}`); return new Float32Array(b.buffer, b.byteOffset, b.length / 4); };
const { reach, lift } = JSON.parse(readFileSync(`${folder}/args.json`, 'utf8')), tris = floats('tris'), points = floats('points'), normals = floats('normals'), dirs = floats('directions');
const count = tris.length / 9, order = Uint32Array.from({ length: count }, (_, i) => i), mid = new Float32Array(count * 3);
for (let i = 0; i < count; i++) for (let k = 0; k < 3; k++) mid[i * 3 + k] = (tris[i * 9 + k] + tris[i * 9 + 3 + k] + tris[i * 9 + 6 + k]) / 3;
// Boxes: six bounds a node; `child` the right child (the left is the next node), or -1 - first triangle for a leaf of `many`.
const box = new Float32Array(count * 12), child = new Int32Array(count * 2), many = new Uint8Array(count * 2);
let nodes = 0;
function grow(from, to) {
  const n = nodes++, lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], cl = [Infinity, Infinity, Infinity], ch = [-Infinity, -Infinity, -Infinity];
  for (let j = from; j < to; j++) for (let k = 0, i = order[j]; k < 3; k++) {
    const a = tris[i * 9 + k], b = tris[i * 9 + 3 + k], c = tris[i * 9 + 6 + k], m = mid[i * 3 + k];
    lo[k] = Math.min(lo[k], a, b, c); hi[k] = Math.max(hi[k], a, b, c); cl[k] = Math.min(cl[k], m); ch[k] = Math.max(ch[k], m);
  }
  for (let k = 0; k < 3; k++) { box[n * 6 + k] = lo[k] - 1e-6; box[n * 6 + 3 + k] = hi[k] + 1e-6; }
  if (to - from <= 4) { child[n] = -1 - from; many[n] = to - from; return; }
  const size = [0, 1, 2].map(k => ch[k] - cl[k]), axis = size.indexOf(Math.max(...size)), half = (from + to) >> 1;
  order.subarray(from, to).sort((a, b) => mid[a * 3 + axis] - mid[b * 3 + axis]);
  grow(from, half); child[n] = nodes; grow(half, to);
}
grow(0, count);
// The triangles in the order of the leaves: corner and two edges.
const packed = new Float32Array(count * 9);
for (let j = 0; j < count; j++) for (let k = 0, i = order[j] * 9; k < 3; k++) { packed[j * 9 + k] = tris[i + k]; packed[j * 9 + 3 + k] = tris[i + 3 + k] - tris[i + k]; packed[j * 9 + 6 + k] = tris[i + 6 + k] - tris[i + k]; }
const stack = new Int32Array(64);
/** Distance to the nearest hit, or `far`. */
function cast(ox, oy, oz, dx, dy, dz, far) {
  const ix = 1 / dx, iy = 1 / dy, iz = 1 / dz;
  let top = 0, best = far;
  stack[top++] = 0;
  while (top) {
    const n = stack[--top], b = n * 6;
    const ax = (box[b] - ox) * ix, bx = (box[b + 3] - ox) * ix, ay = (box[b + 1] - oy) * iy, by = (box[b + 4] - oy) * iy, az = (box[b + 2] - oz) * iz, bz = (box[b + 5] - oz) * iz;
    const near = Math.max(Math.min(ax, bx), Math.min(ay, by), Math.min(az, bz), 0), end = Math.min(Math.max(ax, bx), Math.max(ay, by), Math.max(az, bz), best);
    if (!(near <= end)) continue;
    if (child[n] >= 0) { stack[top++] = child[n]; stack[top++] = n + 1; continue; }
    for (let j = -1 - child[n], last = j + many[n]; j < last; j++) {
      const t = j * 9, e1x = packed[t + 3], e1y = packed[t + 4], e1z = packed[t + 5], e2x = packed[t + 6], e2y = packed[t + 7], e2z = packed[t + 8];
      const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x, det = e1x * px + e1y * py + e1z * pz;
      if (det > -1e-14 && det < 1e-14) continue;
      const inv = 1 / det, sx = ox - packed[t], sy = oy - packed[t + 1], sz = oz - packed[t + 2], u = (sx * px + sy * py + sz * pz) * inv;
      if (u < 0 || u > 1) continue;
      const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x, v = (dx * qx + dy * qy + dz * qz) * inv;
      if (v < 0 || u + v > 1) continue;
      const d = (e2x * qx + e2y * qy + e2z * qz) * inv;
      if (d >= 0 && d < best) best = d;
    }
  }
  return best;
}
const total = points.length / 3, out = new Float32Array(total * 4);
for (let i = 0; i < total; i++) {
  const nx = normals[i * 3], ny = normals[i * 3 + 1], nz = normals[i * 3 + 2], ox = points[i * 3] + nx * lift, oy = points[i * 3 + 1] + ny * lift, oz = points[i * 3 + 2] + nz * lift;
  let open = 0, all = 0, x = 0, y = 0, z = 0;
  for (let k = 0; k < dirs.length; k += 3) {
    const dx = dirs[k], dy = dirs[k + 1], dz = dirs[k + 2], cosine = dx * nx + dy * ny + dz * nz;
    if (cosine <= 0.05) continue;
    const d = cast(ox, oy, oz, dx, dy, dz, reach), share = cosine * (d >= reach ? 1 : 0.65 * (d / reach) ** 1.5);
    all += cosine; open += share; x += share * dx; y += share * dy; z += share * dz;
  }
  out.set([open / Math.max(all, 1e-6), x + nx * 1e-3, y + ny * 1e-3, z + nz * 1e-3], i * 4);
}
writeFileSync(`${folder}/sky`, Buffer.from(out.buffer));

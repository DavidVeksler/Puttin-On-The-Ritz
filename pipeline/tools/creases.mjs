// node tools/creases.mjs <model.glb> <garment> [out.glb] [--reach <metres>]   Smooths folds that the cloth makes over itself: they read as a split.
// `garment` is its place in human_garment.py SLOTS (0 top, 1 bottom). Works out from edges whose two faces turn away from each other, and leaves hems and openings alone.
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, EXTMeshoptCompression } from '@gltf-transform/extensions';
import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';

const SHARP = -0.1, EDGE = 0.05;          // cosine between the faces; metres kept at an opening
const args = process.argv.slice(2), wide = args.indexOf('--reach');
const REACH = wide < 0 ? 0.022 : Number(args.splice(wide, 2)[1]);          // metres round a fold that move: more than the fold is deep
const [from, garment, to = from] = args, ROUNDS = Math.round(60 * Math.max(1, (REACH / 0.022) ** 2));
await MeshoptDecoder.ready;
await MeshoptEncoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.decoder': MeshoptDecoder, 'meshopt.encoder': MeshoptEncoder });
const doc = await io.read(from), sub = (a, b) => a.map((x, k) => x - b[k]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], len = a => Math.hypot(...a);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], unit = a => { const l = len(a) || 1; return a.map(x => x / l); };
for (const node of doc.getRoot().listNodes()) {
  const mesh = node.getMesh(), name = mesh && (/^cloth_lod/.test(node.getName()) ? node.getName() : mesh.getName());
  if (!name || !/^cloth_lod/.test(name)) continue;
  const prim = mesh.listPrimitives()[0], P = prim.getAttribute('POSITION'), N = prim.getAttribute('NORMAL'), C = prim.getAttribute('COLOR_0'), uv = prim.getAttribute('TEXCOORD_0'), index = prim.getIndices().getArray();
  const m = node.getSkin().getInverseBindMatrices().getElement(0, []), w = node.getSkin().listJoints()[0].getWorldMatrix(), metre = Math.hypot(m[0], m[1], m[2]) * Math.hypot(w[0], w[1], w[2]);
  // One point for every place: seams of the texture split them.
  const first = new Map(), point = new Int32Array(P.getCount()), co = [], split = [];
  for (let i = 0; i < point.length; i++) {
    const p = P.getElement(i, []).map(x => x * metre), part = Math.floor(uv.getElement(i, [])[0] / 10 + 1e-4), key = p.map(x => Math.round(x * 2e4)).join() + ',' + part;
    if (!first.has(key)) { first.set(key, co.length); co.push(p); split.push([]); }
    split[point[i] = first.get(key)].push(i);
  }
  const faces = [], sides = new Map(), near = co.map(() => new Set());
  for (let t = 0; t < index.length; t += 3) {
    const f = [0, 1, 2].map(k => point[index[t + k]]);
    if (Math.floor(uv.getElement(index[t], [])[0] / 10 + 1e-4) !== +garment || new Set(f).size < 3) continue;
    const id = faces.push(f) - 1;
    f.forEach((a, k) => { const b = f[(k + 1) % 3], key = a < b ? a + ',' + b : b + ',' + a; near[a].add(b); near[b].add(a); sides.has(key) ? sides.get(key).push(id) : sides.set(key, [id]); });
  }
  const normal = f => unit(cross(sub(co[f[1]], co[f[0]]), sub(co[f[2]], co[f[0]])));
  const open = new Set(), sharp = new Set();
  for (const [key, on] of sides) {
    const ends = key.split(',').map(Number);
    if (on.length === 1) ends.forEach(v => open.add(v));
    else if (on.length === 2 && dot(normal(faces[on[0]]), normal(faces[on[1]])) < SHARP) ends.forEach(v => sharp.add(v));
  }
  /** Metres along the cloth from a set of points, up to a limit. */
  const spread = (set, limit) => {
    const far = new Map([...set].map(v => [v, 0])), queue = [...set];
    while (queue.length) { const v = queue.shift(), d = far.get(v); for (const n of near[v]) { const e = d + len(sub(co[n], co[v])); if (e < limit && e < (far.get(n) ?? Infinity)) { far.set(n, e); queue.push(n); } } }
    return far;
  };
  const kept = spread(open, EDGE), core = [...sharp].filter(v => !kept.has(v)), area = spread(core, REACH);
  for (const v of kept.keys()) area.delete(v);
  if (!area.size) { console.log(name, 'no folds'); continue; }
  const before = new Map([...area.keys()].map(v => [v, co[v]])), size = C?.getElementSize(), tone = C && co.map((_, v) => split[v].length ? C.getElement(split[v][0], []) : 0);
  for (let r = 0; r < ROUNDS; r++) for (const [v, d] of area) {
    const ring = [...near[v]], share = 0.7 * (1 - d / REACH);
    if (!ring.length) continue;
    co[v] = co[v].map((x, k) => x + (ring.reduce((s, n) => s + co[n][k], 0) / ring.length - x) * share);
    if (C) tone[v] = tone[v].map((x, k) => x + (ring.reduce((s, n) => s + tone[n][k], 0) / ring.length - x) * share);
  }
  const sum = new Map([...area.keys()].map(v => [v, [0, 0, 0]]));
  for (const f of faces) { const n = cross(sub(co[f[1]], co[f[0]]), sub(co[f[2]], co[f[0]])); for (const v of f) if (sum.has(v)) sum.set(v, sum.get(v).map((x, k) => x + n[k])); }
  let most = 0;
  for (const [v, old] of before) {
    most = Math.max(most, len(sub(co[v], old)));
    const n = unit(sum.get(v));
    for (const i of split[v]) {
      P.setElement(i, co[v].map(x => Math.max(-1, Math.min(1, x / metre))));
      const was = N.getElement(i, []); N.setElement(i, was.length > 3 ? [...n, was[3]] : n);
      if (C) C.setElement(i, tone[v].slice(0, size));
    }
  }
  console.log(name, 'folds', core.length, 'moved', area.size, 'points, most', (most * 1000).toFixed(0), 'mm, heights', [...new Set(core.map(v => (Math.round(co[v][1] * 10) / 10).toFixed(1)))].join(' '));
}
doc.createExtension(EXTMeshoptCompression).setRequired(true).setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });
await io.write(to, doc);

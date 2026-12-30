// node tools/loose.mjs <model.glb> [out.glb]   Thins the loose strands of a finished ponytail to single hairs that hang closer.
// The same rule as `loose` in tools/hair.py, for a model whose guides are not at hand. A model it has thinned is left alone.
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, EXTMeshoptCompression } from '@gltf-transform/extensions';
import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';

const [from, to = from] = process.argv.slice(2);
await MeshoptDecoder.ready;
await MeshoptEncoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.decoder': MeshoptDecoder, 'meshopt.encoder': MeshoptEncoder });
const doc = await io.read(from), seeded = i => { const x = Math.sin(i * 12.9898) * 43758.5453; return x - Math.floor(x); };
for (const node of doc.getRoot().listNodes()) {
  const mesh = node.getMesh(), name = mesh && (/^hair_lod/.test(node.getName()) ? node.getName() : mesh.getName());
  if (!name || !/^hair_lod/.test(name) || mesh.getExtras().loose) continue;
  const prim = mesh.listPrimitives()[0], P = prim.getAttribute('POSITION'), uv = prim.getAttribute('TEXCOORD_0'), bake = prim.getAttribute('COLOR_0'), index = prim.getIndices().getArray();
  // whole numbers to metres: the size lies in the inverse binds
  const [m, j] = [node.getSkin().getInverseBindMatrices().getElement(0, []), node.getSkin().listJoints()[0].getWorldMatrix()], metre = Math.hypot(m[0], m[1], m[2]) * Math.hypot(j[0], j[1], j[2]);
  // Cards are the connected pieces.
  const owner = Int32Array.from({ length: P.getCount() }, (_, i) => i), find = i => { while (owner[i] !== i) i = owner[i] = owner[owner[i]]; return i; };
  for (let i = 0; i < index.length; i += 3) { const a = find(index[i]); owner[find(index[i + 1])] = a; owner[find(index[i + 2])] = find(a); }
  const cards = new Map();
  for (let i = 0; i < P.getCount(); i++) { const c = find(i); if (!cards.has(c)) cards.set(c, []); cards.get(c).push(i); }
  const array = P.getArray().slice(), limit = array instanceof Int16Array ? 32767 : 1, dropped = new Set();
  const rowsOf = points => { const rows = new Map(); for (const i of points) { const f = Math.round(uv.getElement(i, [])[1] * 200); if (!rows.has(f)) rows.set(f, []); rows.get(f).push(i); } return rows; };
  const most = Math.max(...[...cards.values()].map(rowsOf).filter(r => [...r.values()].every(x => x.length === 2)).map(r => r.size));
  let n = 0;
  for (const [id, points] of cards) {
    // A loose strand (hair-cut.ts, kind 2): the sheet's whole length on it, as many rows as the tail's, and it never swings with the tail. The hairline's have half the rows.
    const rows = rowsOf(points);
    const order = [...rows.keys()].sort((a, b) => a - b);
    if (order.length !== most || order.at(-1) < 198 || order.some(f => rows.get(f).length !== 2)) continue;
    const end = bake.getElement(rows.get(order.at(-1))[0], []);
    if (Math.abs(end[2] - 0.35) > 0.02 || end[3] < 0.98) continue;
    const at = i => P.getElement(i, []), middle = f => { const [a, b] = rows.get(f).map(at); return a.map((x, k) => (x + b[k]) / 2); };
    const first = middle(order[0]), last = middle(order.at(-1));
    if (++n % 3 === 0) { dropped.add(id); continue; }
    const drift = [0, 1, 2].map(k => (seeded(n * 3 + k) - 0.5) * 0.012 / metre), thin = 0.22 + 0.16 * seeded(n + 77);
    for (const f of order) {
      const t = f / order.at(-1), c = middle(f);
      for (const i of rows.get(f)) at(i).forEach((x, k) => {
        // half of the bow goes, and no two keep to one line
        const chord = first[k] + (last[k] - first[k]) * t, centre = c[k] + (chord - c[k]) * 0.5 + drift[k] * t;
        array[i * 3 + k] = Math.max(-limit, Math.min(limit, Math.round((centre + (x - c[k]) * thin) * limit)));
      });
    }
  }
  if (!n) continue;
  mesh.setExtras({ ...mesh.getExtras(), loose: 'thin' });
  P.setArray(array);
  if (dropped.size) { const kept = []; for (let i = 0; i < index.length; i += 3) if (!dropped.has(find(index[i]))) kept.push(index[i], index[i + 1], index[i + 2]); prim.getIndices().setArray(new index.constructor(kept)); }
  console.log(name, 'loose strands', n, 'dropped', dropped.size);
}
doc.createExtension(EXTMeshoptCompression).setRequired(true).setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });
await io.write(to, doc);

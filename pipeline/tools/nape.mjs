// node tools/nape.mjs <model.glb> [out.glb]   Softens the shade baked on the neck, the shoulders and the upper back.
// The bake takes hair and collars for solid bodies that touch the skin, so their shade is black and ends at a hard edge,
// and the mean direction of open sky (uv1, octahedral) jumps from point to point beneath them. That direction is drawn to the skin's own normal. A model it has softened is left alone.
import { NodeIO } from "@gltf-transform/core";
import {
  ALL_EXTENSIONS,
  EXTMeshoptCompression,
} from "@gltf-transform/extensions";
import { MeshoptDecoder, MeshoptEncoder } from "meshoptimizer";

const LEAST = 0.34,
  WIDE = 0.022; // open sky left under hair; metres the edge is spread over
const [from, to = from] = process.argv.slice(2);
await MeshoptDecoder.ready;
await MeshoptEncoder.ready;
const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({
    "meshopt.decoder": MeshoptDecoder,
    "meshopt.encoder": MeshoptEncoder,
  });
const doc = await io.read(from),
  unit = (a) => {
    const l = Math.hypot(...a) || 1;
    return a.map((x) => x / l);
  },
  side = (x) => (x >= 0 ? 1 : -1);
const unfold = ([u, v]) => {
  let x = u * 2 - 1,
    y = v * 2 - 1;
  const z = 1 - Math.abs(x) - Math.abs(y);
  if (z < 0)
    [x, y] = [(1 - Math.abs(y)) * side(x), (1 - Math.abs(x)) * side(y)];
  return unit([x, y, z]);
};
const fold = (a) => {
  const s = Math.abs(a[0]) + Math.abs(a[1]) + Math.abs(a[2]);
  let [x, y, z] = a.map((c) => c / s);
  if (z < 0)
    [x, y] = [(1 - Math.abs(y)) * side(x), (1 - Math.abs(x)) * side(y)];
  return [x * 0.5 + 0.5, y * 0.5 + 0.5];
};
let done = 0;
for (const node of doc.getRoot().listNodes()) {
  const mesh = node.getMesh(),
    name =
      mesh &&
      (/^skin_lod/.test(node.getName()) ? node.getName() : mesh.getName());
  if (!name || !/^skin_lod/.test(name) || mesh.getExtras().nape) continue;
  const prim = mesh.listPrimitives()[0],
    P = prim.getAttribute("POSITION"),
    C = prim.getAttribute("COLOR_0"),
    J = prim.getAttribute("JOINTS_0"),
    W = prim.getAttribute("WEIGHTS_0"),
    N = prim.getAttribute("NORMAL"),
    O = prim.getAttribute("TEXCOORD_1"),
    index = prim.getIndices().getArray();
  const m = node.getSkin().getInverseBindMatrices().getElement(0, []),
    w = node.getSkin().listJoints()[0].getWorldMatrix(),
    metre = Math.hypot(m[0], m[1], m[2]) * Math.hypot(w[0], w[1], w[2]);
  const upper = node
    .getSkin()
    .listJoints()
    .map((j) =>
      /(^|:)(Neck|Spine[12]|LeftShoulder|RightShoulder)$/.test(j.getName()),
    );
  // One point for every place: seams of the texture split them.
  const first = new Map(),
    point = new Int32Array(P.getCount()),
    at = [],
    sky = [],
    share = [],
    way = [];
  for (let i = 0; i < point.length; i++) {
    const p = P.getElement(i, []).map((x) => x * metre),
      key = p.map((x) => Math.round(x * 2e4)).join();
    if (!first.has(key)) {
      const j = J.getElement(i, []),
        k = W.getElement(i, []);
      first.set(key, at.push(p) - 1);
      sky.push(C.getElement(i, [])[0]);
      {
        const o = unfold(O.getElement(i, [])),
          n = unit(N.getElement(i, []).slice(0, 3));
        way.push(unit(o.map((x, k) => x + n[k] * 1.5)));
      }
      share.push(j.reduce((s, b, n) => s + (upper[b] ? k[n] : 0), 0));
    }
    point[i] = first.get(key);
  }
  const near = at.map(() => new Set());
  for (let t = 0; t < index.length; t += 3)
    for (let k = 0; k < 3; k++) {
      const a = point[index[t + k]],
        b = point[index[t + ((k + 1) % 3)]];
      if (a !== b) {
        near[a].add(b);
        near[b].add(a);
      }
    }
  let length = 0,
    edges = 0;
  const area = share.flatMap((s, v) => (s > 0 && near[v].size ? [v] : []));
  for (const v of area)
    for (const n of near[v]) {
      length += Math.hypot(...at[v].map((x, k) => x - at[n][k]));
      edges++;
    }
  let open = way,
    soft = sky.map((s, v) => (share[v] > 0 ? LEAST + (1 - LEAST) * s : s));
  for (
    let r = Math.max(1, Math.round((WIDE / (length / edges)) ** 2));
    r > 0;
    r--
  ) {
    const next = soft.slice(),
      turned = open.slice();
    for (const v of area) {
      let s = 0;
      for (const n of near[v]) s += soft[n];
      next[v] = (soft[v] + s / near[v].size) / 2;
      const d = [0, 0, 0];
      for (const n of near[v]) for (let k = 0; k < 3; k++) d[k] += open[n][k];
      turned[v] = unit(open[v].map((x, k) => x + d[k] / near[v].size));
    }
    soft = next;
    open = turned;
  }
  for (let i = 0; i < point.length; i++) {
    const v = point[i],
      s = Math.min(1, share[v] * 1.5);
    if (s > 0) {
      const c = C.getElement(i, []);
      c[0] += (soft[v] - c[0]) * s;
      C.setElement(i, c);
      const o = unfold(O.getElement(i, []));
      O.setElement(i, fold(unit(o.map((x, k) => x + (open[v][k] - x) * s))));
    }
  }
  mesh.setExtras({ ...mesh.getExtras(), nape: "soft" });
  done++;
}
if (done) {
  doc
    .createExtension(EXTMeshoptCompression)
    .setRequired(true)
    .setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });
  await io.write(to, doc);
}
console.log(from.split(/[\\/]/).pop(), "levels softened", done);

// node tools/shoes.mjs <model.glb> <donor.glb> [out.glb] [--below <metres>]   Gives a finished model the shoes of another build of the same person.
// The clothes stay as they are. The skin comes from the donor, because it is cut to the shoes that cover it.
// With --below only the skin under that height comes from the donor, and the rest of the model stays as finished.
import { NodeIO } from "@gltf-transform/core";
import {
  ALL_EXTENSIONS,
  EXTMeshoptCompression,
} from "@gltf-transform/extensions";
import { MeshoptDecoder, MeshoptEncoder } from "meshoptimizer";

const SHOES = 2; // the garment's place in human_garment.py SLOTS: whole part of its cloth u over 10
const args = process.argv.slice(2),
  under = args.indexOf("--below"),
  BELOW = under < 0 ? Infinity : Number(args.splice(under, 2)[1]);
const [into, donor, to = into] = args;
await MeshoptDecoder.ready;
await MeshoptEncoder.ready;
const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({
    "meshopt.decoder": MeshoptDecoder,
    "meshopt.encoder": MeshoptEncoder,
  });
const doc = await io.read(into),
  other = await io.read(donor);
const partsOf = (d) =>
  new Map(
    d
      .getRoot()
      .listNodes()
      .filter((n) => n.getMesh())
      .map((n) => [
        /_lod\d/.test(n.getName()) ? n.getName() : n.getMesh().getName(),
        n,
      ]),
  );
const mine = partsOf(doc),
  theirs = partsOf(other);
/** Whole numbers to metres: a scale and an offset, the same for every joint of a skin in its bind pose. */
const metre = (node) => {
  const m = node.getSkin().getInverseBindMatrices().getElement(0, []),
    w = node.getSkin().listJoints()[0].getWorldMatrix(),
    p = [];
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++)
      p.push([0, 1, 2, 3].reduce((s, k) => s + w[k * 4 + r] * m[c * 4 + k], 0));
  if ([1, 2, 4, 6, 8, 9].some((i) => Math.abs(p[i]) > 1e-3 * Math.abs(p[0])))
    throw new Error("a turned bind pose");
  return { size: [p[0], p[5], p[10]], at: p.slice(12, 15) };
};
/** Makes room in the box a mesh's whole numbers span: the points shrink in it, and the inverse binds grow by as much. */
const widen = (node, by) => {
  const prim = node.getMesh().listPrimitives()[0],
    skin = node.getSkin(),
    e = [];
  for (const part of [prim, ...prim.listTargets()]) {
    const at = part.getAttribute("POSITION");
    if (at?.getNormalized())
      for (let i = 0; i < at.getCount(); i++)
        at.setElement(
          i,
          at.getElement(i, e).map((x) => x / by),
        );
    else throw new Error("positions are not whole numbers");
  }
  if (
    doc
      .getRoot()
      .listNodes()
      .filter((n) => n.getSkin() === skin).length > 1
  )
    throw new Error("a skin of several meshes");
  const binds = skin.getInverseBindMatrices().clone();
  for (let i = 0; i < binds.getCount(); i++)
    binds.setElement(
      i,
      binds.getElement(i, []).map((x, k) => (k < 12 ? x * by : x)),
    );
  skin.setInverseBindMatrices(binds);
};
/** An upper modelled apart from its sole is open underneath, inside the sole. A strip between the points of that edge closes it; no point moves. */
const closeSoles = ({ points, tris }, prim, m) => {
  const at = prim.getAttribute("POSITION"),
    spot = points.map((v) =>
      at.getElement(v, []).map((x, k) => x * m.size[k] + m.at[k]),
    ),
    first = new Map(),
    one = spot.map((p, i) => {
      const k = p.map((x) => Math.round(x * 2e4)).join();
      if (!first.has(k)) first.set(k, i);
      return first.get(k);
    }),
    sides = new Set(),
    next = new Map();
  for (let i = 0; i < tris.length; i += 3)
    for (let k = 0; k < 3; k++)
      sides.add(`${one[tris[i + k]]},${one[tris[i + ((k + 1) % 3)]]}`);
  for (const side of sides) {
    const [a, b] = side.split(",").map(Number);
    if (a !== b && !sides.has(`${b},${a}`)) next.set(a, b);
  }
  const floor = Math.min(...spot.map((p) => p[1]));
  while (next.size) {
    const loop = [next.keys().next().value];
    for (let v; (v = next.get(loop.at(-1))) !== undefined;) {
      next.delete(loop.at(-1));
      if (v === loop[0]) break;
      loop.push(v);
    }
    next.delete(loop.at(-1));
    const mean = [0, 1, 2].map(
        (k) => loop.reduce((t, v) => t + spot[v][k], 0) / loop.length,
      ),
      flat = (v, w) => Math.hypot(spot[v][0] - w[0], spot[v][2] - w[2]);
    const farthest = (w) =>
      loop.reduce((x, v) => (flat(v, w) > flat(x, w) ? v : x));
    const start = farthest(mean),
      end = farthest(spot[start]);
    // The opening for the foot stands higher.
    if (mean[1] > floor + 0.018 || flat(end, spot[start]) < 0.15) continue;
    const from = loop.indexOf(start),
      round = [...loop.slice(from), ...loop.slice(0, from)],
      turn = round.indexOf(end),
      there = round.slice(0, turn + 1),
      back = [start, ...round.slice(turn).reverse()];
    for (let i = 0, j = 0; i < there.length - 1 || j < back.length - 1;) {
      const ahead =
        j === back.length - 1 ||
        (i < there.length - 1 &&
          flat(there[i + 1], spot[start]) <= flat(back[j + 1], spot[start]));
      const tri = ahead
        ? [there[i + 1], there[i], back[j]]
        : [back[j], back[j + 1], there[i]];
      if (new Set(tri).size === 3) tris.push(...tri);
      ahead ? i++ : j++;
    }
  }
};
const names = (node) =>
  node
    .getSkin()
    .listJoints()
    .map((j) => j.getName());
for (const [name, node] of mine) {
  const kind = /^(cloth|skin)_lod\d/.exec(name)?.[1],
    from = theirs.get(name);
  if (!kind) continue;
  let a = metre(node);
  const b = metre(from),
    joints = names(from).map((j) => names(node).indexOf(j));
  if (joints.includes(-1)) throw new Error(name + ": not the same skeleton");
  const p = node.getMesh().listPrimitives()[0],
    q = from.getMesh().listPrimitives()[0];
  // Where a triangle stands, in metres; both parts keep the triangles that cross the line, so no gap opens between them.
  const heights = (prim, m) => {
    const at = prim.getAttribute("POSITION"),
      e = [];
    return (v) => (at.getElement(v, e), e[1] * m.size[1] + m.at[1]);
  };
  const keep = (prim, test) => {
    const index = prim.getIndices().getArray(),
      uv = prim.getAttribute("TEXCOORD_0"),
      at = new Map(),
      tris = [];
    for (let i = 0; i < index.length; i += 3) {
      if (
        !test(Math.floor(uv.getElement(index[i], [])[0] / 10 + 1e-4), [
          index[i],
          index[i + 1],
          index[i + 2],
        ])
      )
        continue;
      for (let k = 0; k < 3; k++) {
        const v = index[i + k];
        if (!at.has(v)) at.set(v, at.size);
        tris.push(at.get(v));
      }
    }
    return { points: [...at.keys()], tris };
  };
  const mineAt = heights(p, a),
    theirsAt = heights(q, b);
  const own = keep(p, (g, t) =>
      kind === "cloth" ? g !== SHOES : t.some((v) => mineAt(v) > BELOW),
    ),
    theirsKept = keep(q, (g, t) =>
      kind === "skin" ? t.some((v) => theirsAt(v) < BELOW) : g === SHOES,
    ),
    n = own.points.length;
  if (kind === "cloth") closeSoles(theirsKept, q, b);
  let far = 0;
  const reach = q.getAttribute("POSITION"),
    spot = [];
  for (const v of theirsKept.points) {
    reach.getElement(v, spot);
    for (let k = 0; k < 3; k++)
      far = Math.max(
        far,
        Math.abs((spot[k] * b.size[k] + b.at[k] - a.at[k]) / a.size[k]),
      );
  }
  if (far > 1 && p.getAttribute("POSITION").getNormalized()) {
    widen(node, far * 1.001);
    a = metre(node);
  }
  const merge = (mineOf, theirsOf, how, delta) => {
    if (!mineOf || (!theirsOf && !(delta && kind === "cloth")))
      throw new Error(name + ": " + how + " is missing in one of the models");
    const size = mineOf.getElementSize(),
      Type = mineOf.getArray().constructor,
      out = new Type((n + theirsKept.points.length) * size),
      e = [];
    // Unnormalised storage: each accessor converts to and from its own whole numbers.
    const array = mineOf.clone().setArray(out);
    own.points.forEach((v, i) => array.setElement(i, mineOf.getElement(v, e)));
    theirsKept.points.forEach((v, i) => {
      // Shoes keep their form in a stride: a shape the donor lacks does not move them.
      if (!theirsOf)
        return void array.setElement(n + i, new Array(size).fill(0));
      theirsOf.getElement(v, e);
      if (how === "POSITION")
        for (let k = 0; k < 3; k++)
          e[k] =
            (e[k] * b.size[k] + (delta ? 0 : b.at[k] - a.at[k])) / a.size[k];
      if (/^JOINTS/.test(how)) for (let k = 0; k < 4; k++) e[k] = joints[e[k]];
      if (
        how === "POSITION" &&
        mineOf.getNormalized() &&
        e.some((x) => Math.abs(x) > 1)
      )
        throw new Error(`${name}: outside the model's range`);
      array.setElement(n + i, e);
    });
    return array;
  };
  for (const s of p.listSemantics())
    p.setAttribute(s, merge(p.getAttribute(s), q.getAttribute(s), s));
  p.listTargets().forEach((t, i) => {
    const u = q.listTargets()[i];
    for (const s of t.listSemantics())
      t.setAttribute(s, merge(t.getAttribute(s), u?.getAttribute(s), s, true));
  });
  const tris = [...own.tris, ...theirsKept.tris.map((v) => v + n)],
    Index = n + theirsKept.points.length > 65535 ? Uint32Array : Uint16Array;
  p.setIndices(p.getIndices().clone().setArray(new Index(tris)));
  console.log(
    name,
    "kept",
    own.tris.length / 3,
    "took",
    theirsKept.tris.length / 3,
  );
}
const { prune } = await import("@gltf-transform/functions");
await doc.transform(
  prune({ keepAttributes: true, keepLeaves: true, keepExtras: true }),
);
doc
  .createExtension(EXTMeshoptCompression)
  .setRequired(true)
  .setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });
await io.write(to, doc);

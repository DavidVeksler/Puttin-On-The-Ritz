// node tailor/dress.mjs <finished.glb> <folder of suit.py> <out.glb>
// Puts the clothes of tailor/suit.py on a finished person: all four levels of the cloth are replaced, the skin under them goes, and the face, eyes, hair and hands stay.
import { readFileSync, statSync } from "node:fs";
import { NodeIO } from "@gltf-transform/core";
import {
  ALL_EXTENSIONS,
  EXTMeshoptCompression,
} from "@gltf-transform/extensions";
import { prune } from "@gltf-transform/functions";
import {
  MeshoptDecoder,
  MeshoptEncoder,
  MeshoptSimplifier,
} from "meshoptimizer";
import * as THREE from "three";

const [from, folder, to] = process.argv.slice(2);
/** Left out of the third and of the last level. */
const TRIM = [
  ["lace", "facing", "cap", "jet", "sock", "band"],
  ["lace", "facing", "cap", "jet", "sock", "band", "button", "flap", "welt"],
];
/** Metres that what lies on the shell stands off it in the third level; twice as much in the last. */
const LAYERS = {
  shell: 0.0015,
  sleeve: 0.0015,
  lapel: 0.0045,
  collar: 0.0045,
  square: 0.0045,
  welt: 0.004,
  flap: 0.004,
  button: 0.003,
  leaf: 0.001,
  knot: 0.002,
  blade: 0.002,
  front: -0.002,
};
/** Triangles of each level. */
const BUDGET = [40000, 18000, 6000, 1500];
await Promise.all([
  MeshoptDecoder.ready,
  MeshoptEncoder.ready,
  MeshoptSimplifier.ready,
]);
const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({
    "meshopt.decoder": MeshoptDecoder,
    "meshopt.encoder": MeshoptEncoder,
  });
const about = JSON.parse(readFileSync(folder + "/suit.json", "utf8")),
  raw = readFileSync(folder + "/suit.bin"),
  bytes = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
let cursor = 0;
const take = (Type, n) => {
  const out = new Type(bytes, cursor, n);
  cursor += out.byteLength;
  return out;
};
const N = about.points,
  B = about.bones.length,
  co = take(Float32Array, N * 3),
  normal = take(Float32Array, N * 3),
  uv = take(Float32Array, N * 2),
  way = take(Float32Array, N * 3),
  sky = take(Float32Array, N),
  edge = take(Float32Array, N),
  share = take(Float32Array, N * B),
  body = take(Float32Array, about.skin * 3),
  tri = take(Uint32Array, about.triangles * 3),
  hidden = take(Uint8Array, about.skin);

/** The nearest of many points, by cells. */
function nearest(points, cell = 0.02) {
  const cells = new Map(),
    key = (x, y, z) => `${x},${y},${z}`,
    at = (v) => Math.floor(v / cell);
  for (let i = 0; i < points.length / 3; i++) {
    const k = key(...[0, 1, 2].map((c) => at(points[i * 3 + c])));
    cells.has(k) ? cells.get(k).push(i) : cells.set(k, [i]);
  }
  return (p) => {
    let best = -1,
      far = Infinity;
    for (let ring = 1; ring < 12 && best < 0; ring += 2)
      for (let x = -ring; x <= ring; x++)
        for (let y = -ring; y <= ring; y++)
          for (let z = -ring; z <= ring; z++)
            for (const i of cells.get(
              key(at(p[0]) + x, at(p[1]) + y, at(p[2]) + z),
            ) ?? []) {
              const d =
                (points[i * 3] - p[0]) ** 2 +
                (points[i * 3 + 1] - p[1]) ** 2 +
                (points[i * 3 + 2] - p[2]) ** 2;
              if (d < far) [far, best] = [d, i];
            }
    return best;
  };
}
/** Whole numbers to metres, the same for every joint of a skin in its bind pose. */
const metres = (node) => {
  const skin = node.getSkin();
  return new THREE.Matrix4()
    .fromArray(skin.listJoints()[0].getWorldMatrix())
    .multiply(
      new THREE.Matrix4().fromArray(
        skin.getInverseBindMatrices().getElement(0, []),
      ),
    );
};
const placed = (node, attribute) => {
  const m = metres(node),
    v = new THREE.Vector3(),
    out = new Float32Array(attribute.getCount() * 3);
  for (let i = 0; i < attribute.getCount(); i++)
    v.fromArray(attribute.getElement(i, []))
      .applyMatrix4(m)
      .toArray(out, i * 3);
  return out;
};

const doc = await io.read(from),
  root = doc.getRoot(),
  buffer = root.listBuffers()[0],
  nodes = new Map(
    root
      .listNodes()
      .filter((n) => n.getMesh())
      .map((n) => [
        /_lod\d/.test(n.getName()) ? n.getName() : n.getMesh().getName(),
        n,
      ]),
  ),
  accessor = (type, array, normalized = false) =>
    doc
      .createAccessor()
      .setType(type)
      .setArray(array)
      .setNormalized(normalized)
      .setBuffer(buffer),
  clamp = (v, a, b) => Math.min(b, Math.max(a, v)),
  whole = (values, limit, Type) =>
    Type.from(values, (x) =>
      Math.round(
        clamp(x, limit < 40000 && Type === Int16Array ? -1 : 0, 1) * limit,
      ),
    );

// The breath lifts the new cloth as it did the old.
const old = nodes.get("cloth_lod0"),
  oldPrim = old.getMesh().listPrimitives()[0],
  oldAt = nearest(placed(old, oldPrim.getAttribute("POSITION"))),
  oldBreath = oldPrim.listTargets()[0]?.getAttribute("POSITION"),
  scale = new THREE.Vector3().setFromMatrixScale(metres(old));

/** Octahedral pair of a direction, as src/humans/materials.ts reads it. */
const pair = (x, y, z) => {
  const s = Math.abs(x) + Math.abs(y) + Math.abs(z) || 1;
  let a = x / s,
    b = y / s;
  if (z < 0)
    [a, b] = [
      (1 - Math.abs(b)) * (a >= 0 ? 1 : -1),
      (1 - Math.abs(a)) * (b >= 0 ? 1 : -1),
    ];
  return [a * 0.5 + 0.5, b * 0.5 + 0.5];
};
/** What a close-up looks at keeps every point at the finest level. */
const close = new Uint8Array(N);
for (const part of about.parts)
  if (["knot", "leaf", "collar", "lapel"].includes(part.name))
    close.fill(1, part.from, part.to);
for (const [level, budget] of BUDGET.entries()) {
  // The shade along the lapels is narrower than the farthest level's triangles, which would smear it.
  const light = sky.map((v, i) => (level > 2 ? v : v * edge[i])),
    look = new Float32Array(N * 4); // what must not be lost with a point: where it faces and its light
  for (let i = 0; i < N; i++)
    look.set([...normal.subarray(i * 3, i * 3 + 3), light[i]], i * 4);
  const node = nodes.get("cloth_lod" + level),
    skin = node.getSkin(),
    joints = skin
      .listJoints()
      .map((j) => j.getName().replace(/^mixamorig:?/, "")),
    column = about.bones.map((b) => joints.indexOf(b));
  if (column.includes(-1)) throw new Error("not the same skeleton");
  // From afar a lining and what is sewn on would only show through as specks. What lies on top stands off a little further, as coarse sheets cut corners.
  const out = new Uint8Array(N),
    at = co.slice();
  if (level > 1)
    for (const part of about.parts) {
      out.fill(1, part.lining, part.to);
      if (TRIM[level - 2].includes(part.name)) out.fill(1, part.from, part.to);
      const lift = (LAYERS[part.name] ?? 0) * (level - 1);
      for (let i = part.from * 3; i < part.to * 3; i++)
        at[i] += normal[i] * lift;
    }
  const cloth = tri.filter((_, i) => {
    const t = i - (i % 3);
    return !(out[tri[t]] || out[tri[t + 1]] || out[tri[t + 2]]);
  });
  const [index, error] = MeshoptSimplifier.simplifyWithAttributes(
    cloth,
    at,
    3,
    look,
    4,
    [0.35, 0.35, 0.35, 0.25],
    level ? null : close,
    budget * 3,
    1,
    level ? [] : ["LockBorder"],
  );
  const first = new Map(),
    order = [];
  const faces = Array.from(index, (v) => {
    if (!first.has(v)) {
      first.set(v, order.length);
      order.push(v);
    }
    return first.get(v);
  });
  const pick = (values, size) => {
    const out = new Float32Array(order.length * size);
    order.forEach((v, i) =>
      out.set(values.subarray(v * size, v * size + size), i * size),
    );
    return out;
  };
  const P = pick(at, 3),
    box = new THREE.Box3().setFromArray(P),
    middle = box.getCenter(new THREE.Vector3()),
    size = Math.max(...box.getSize(new THREE.Vector3()).toArray()) / 2,
    m = [middle.x, middle.y, middle.z];
  const J = new Uint8Array(order.length * 4),
    W = new Uint8Array(order.length * 4),
    open = new Float32Array(order.length * 2),
    bake = new Uint8Array(order.length * 4).fill(255);
  order.forEach((v, i) => {
    const best = [...share.subarray(v * B, v * B + B)]
      .map((w, k) => [w, column[k]])
      .sort((a, b) => b[0] - a[0])
      .slice(0, 4)
      .map(([w, k]) => [Math.round(w * 255), k]);
    best[0][0] += 255 - best.reduce((s, [w]) => s + w, 0);
    best.forEach(([w, k], c) => {
      W[i * 4 + c] = w;
      J[i * 4 + c] = w ? k : 0;
    });
    open.set(pair(...way.subarray(v * 3, v * 3 + 3)), i * 2);
    bake[i * 4] = Math.round(clamp(light[v], 0, 1) * 255);
    bake[i * 4 + 2] = 0;
  });
  const prim = node.getMesh().listPrimitives()[0];
  for (const name of prim.listSemantics()) prim.setAttribute(name, null);
  for (const t of prim.listTargets()) prim.removeTarget(t);
  prim
    .setAttribute(
      "POSITION",
      accessor(
        "VEC3",
        Int16Array.from(P, (x, i) =>
          Math.round(((x - m[i % 3]) / size) * 32767),
        ),
        true,
      ),
    )
    .setAttribute(
      "NORMAL",
      accessor("VEC3", whole(pick(normal, 3), 32767, Int16Array), true),
    )
    .setAttribute("TEXCOORD_0", accessor("VEC2", pick(uv, 2)))
    .setAttribute(
      "TEXCOORD_1",
      accessor("VEC2", whole(open, 65535, Uint16Array), true),
    )
    .setAttribute("COLOR_0", accessor("VEC4", bake, true))
    .setAttribute("JOINTS_0", accessor("VEC4", J))
    .setAttribute("WEIGHTS_0", accessor("VEC4", W, true))
    .setIndices(
      accessor(
        "SCALAR",
        (order.length > 65535 ? Uint32Array : Uint16Array).from(faces),
      ),
    );
  if (!level && oldBreath) {
    const e = [],
      lift = new Int16Array(order.length * 3);
    for (let i = 0; i < order.length; i++) {
      oldBreath.getElement(oldAt(P.subarray(i * 3, i * 3 + 3)), e);
      [scale.x, scale.y, scale.z].forEach(
        (s, k) => (lift[i * 3 + k] = Math.round(((e[k] * s) / size) * 32767)),
      );
    }
    prim.addTarget(
      doc
        .createPrimitiveTarget("breath")
        .setAttribute("POSITION", accessor("VEC3", lift, true)),
    );
  }
  // Where the whole numbers lie in metres is part of the inverse binds.
  if (root.listNodes().filter((n) => n.getSkin() === skin).length > 1)
    throw new Error("a skin of several meshes");
  const lay = new THREE.Matrix4()
      .makeTranslation(middle)
      .scale(new THREE.Vector3(size, size, size)),
    binds = new Float32Array(skin.listJoints().length * 16);
  skin.listJoints().forEach((j, i) =>
    new THREE.Matrix4()
      .fromArray(j.getWorldMatrix())
      .invert()
      .multiply(lay)
      .toArray(binds, i * 16),
  );
  skin.setInverseBindMatrices(accessor("MAT4", binds));
  console.log(
    "cloth_lod" + level,
    order.length,
    "points",
    faces.length / 3,
    "triangles, error",
    (error * 1000).toFixed(2),
  );
}
const under = nearest(body);
for (let level = 0; level < 4; level++) {
  const node = nodes.get("skin_lod" + level),
    prim = node.getMesh().listPrimitives()[0],
    at = placed(node, prim.getAttribute("POSITION")),
    gone = Uint8Array.from(
      { length: at.length / 3 },
      (_, i) => hidden[under(at.subarray(i * 3, i * 3 + 3))],
    ),
    index = prim.getIndices().getArray(),
    kept = [];
  for (let i = 0; i < index.length; i += 3)
    if (!(gone[index[i]] && gone[index[i + 1]] && gone[index[i + 2]]))
      kept.push(index[i], index[i + 1], index[i + 2]);
  // Points without a triangle go too.
  const used = [...new Set(kept)].sort((a, b) => a - b),
    now = new Map(used.map((v, i) => [v, i])),
    fewer = (a) => {
      const n = a.getElementSize(),
        source = a.getArray(),
        out = new source.constructor(used.length * n);
      used.forEach((v, i) => out.set(source.subarray(v * n, v * n + n), i * n));
      return a.clone().setArray(out);
    };
  for (const s of prim.listSemantics())
    prim.setAttribute(s, fewer(prim.getAttribute(s)));
  for (const t of prim.listTargets())
    for (const s of t.listSemantics())
      t.setAttribute(s, fewer(t.getAttribute(s)));
  prim.setIndices(
    accessor(
      "SCALAR",
      (used.length > 65535 ? Uint32Array : Uint16Array).from(kept, (v) =>
        now.get(v),
      ),
    ),
  );
  console.log(
    "skin_lod" + level,
    index.length / 3,
    "to",
    kept.length / 3,
    "triangles",
  );
}
await doc.transform(
  prune({ keepAttributes: true, keepLeaves: true, keepExtras: true }),
);
doc
  .createExtension(EXTMeshoptCompression)
  .setRequired(true)
  .setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });
await io.write(to, doc);
console.log(
  (statSync(from).size / 1e6).toFixed(2),
  "to",
  (statSync(to).size / 1e6).toFixed(2),
  "MB",
);

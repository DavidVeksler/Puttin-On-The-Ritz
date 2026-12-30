// Openings of the clothes, read from the packed models. Every open edge loop of a garment is either an opening (a limb, the neck or the trunk goes through it), or a tear.
import { readFileSync, writeFileSync } from "node:fs";
import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";

/** The bones a loop can be open for, as (name, from, to). */
const AXES = [
  ["trunk", "Hips", "Neck"],
  ["neck", "Spine2", "Head"],
  ...["Left", "Right"].flatMap((s) => [
    ["upper arm", s + "Shoulder", s + "Arm"],
    ["upper arm", s + "Arm", s + "ForeArm"],
    ["forearm", s + "ForeArm", s + "Hand"],
    ["hand", s + "Hand", s + "HandMiddle1"],
    ["thigh", s + "UpLeg", s + "Leg"],
    ["shin", s + "Leg", s + "Foot"],
    ["foot", s + "Foot", s + "ToeBase"],
  ]),
];
export async function readModel(file) {
  const data = readFileSync(file);
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  const warn = console.warn;
  console.warn = () => {};
  const gltf = await loader.parseAsync(
    data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength),
    "",
  );
  console.warn = warn;
  gltf.scene.updateMatrixWorld(true);
  const meshes = {};
  let bones;
  gltf.scene.traverse((o) => {
    if (!o.isSkinnedMesh) return;
    const name = /_lod\d/.test(o.name) ? o.name : o.geometry.name,
      m = o.skeleton.bones[0].matrixWorld
        .clone()
        .multiply(o.skeleton.boneInverses[0]);
    const g = o.geometry,
      p = new Float32Array(g.attributes.position.count * 3),
      v = new T.Vector3();
    for (let i = 0; i < p.length / 3; i++)
      v.fromBufferAttribute(g.attributes.position, i)
        .applyMatrix4(m)
        .toArray(p, i * 3);
    meshes[name] = { position: p, index: g.index.array, geometry: g, mesh: o };
    bones ??= new Map(
      o.skeleton.bones.map((b) => [
        b.name.replace(/^mixamorig:?/, ""),
        b.getWorldPosition(new T.Vector3()),
      ]),
    );
  });
  return { meshes, bones };
}
/** Points at one place are one point: the texture's seams split them. A garment keeps its own. */
export function weld({ position, geometry }) {
  const first = new Map(),
    uv = geometry.attributes.uv,
    out = new Int32Array(position.length / 3);
  for (let i = 0; i < out.length; i++) {
    const k = [0, 1, 2]
      .map((c) => Math.round(position[i * 3 + c] * 2e4))
      .concat(Math.floor(uv.getX(i) / 10 + 1e-4))
      .join();
    if (!first.has(k)) first.set(k, i);
    out[i] = first.get(k);
  }
  return out;
}
export function loops(part) {
  const at = weld(part),
    { index, position } = part,
    uses = new Map();
  for (let t = 0; t < index.length; t += 3)
    for (let e = 0; e < 3; e++) {
      const a = at[index[t + e]],
        b = at[index[t + ((e + 1) % 3)]];
      if (a === b) continue;
      const k = a < b ? a + "," + b : b + "," + a;
      uses.has(k) ? uses.get(k).n++ : uses.set(k, { n: 1, a, b });
    }
  const near = new Map();
  for (const { n, a, b } of uses.values())
    if (n === 1)
      for (const [p, q] of [
        [a, b],
        [b, a],
      ])
        near.has(p) ? near.get(p).push(q) : near.set(p, [q]);
  // Follow each open edge once. Where edges meet in one point, the sharpest way on closes the smaller loop.
  const used = new Set(),
    key = (a, b) => (a < b ? a + "," + b : b + "," + a),
    out = [];
  const co = (i) => new T.Vector3().fromArray(position, i * 3);
  for (const [start, ways] of near)
    for (const next of ways) {
      if (used.has(key(start, next))) continue;
      const loop = [start];
      let last = start,
        here = next;
      used.add(key(last, here));
      while (here !== start) {
        const seen = loop.indexOf(here);
        if (seen >= 0) {
          out.push(loop.splice(seen));
        }
        loop.push(here);
        const on = near.get(here).filter((n) => !used.has(key(here, n)));
        if (!on.length) break;
        last = here;
        here = on[0];
        used.add(key(last, here));
      }
      if (here === start && loop.length > 2) out.push(loop);
    }
  return out.map((ids) => {
    const points = ids.map(co);
    let round = 0;
    points.forEach(
      (p, i) => (round += p.distanceTo(points[(i + 1) % points.length])),
    );
    return {
      ids,
      points,
      round,
      garment: Math.floor(part.geometry.attributes.uv.getX(ids[0]) / 10 + 1e-4),
    };
  });
}
/** Which limb goes through a loop, if one does. */
export function through({ points }, bones, slack = 0.03) {
  const middle = points
    .reduce((s, p) => s.add(p), new T.Vector3())
    .divideScalar(points.length);
  // The loop's own normal (Newell), and the winding number of the axis' crossing in its plane.
  const n = new T.Vector3();
  points.forEach((p, i) =>
    n.add(
      p
        .clone()
        .sub(middle)
        .cross(points[(i + 1) % points.length].clone().sub(middle)),
    ),
  );
  if (n.length() < 1e-9) return;
  n.normalize();
  const u = new T.Vector3(
      Math.abs(n.x) < 0.9 ? 1 : 0,
      Math.abs(n.x) < 0.9 ? 0 : 1,
      0,
    )
      .cross(n)
      .normalize(),
    v = n.clone().cross(u);
  const flat = points.map((p) => {
    const d = p.clone().sub(middle);
    return [d.dot(u), d.dot(v)];
  });
  for (const [name, from, to] of AXES) {
    if (!bones.has(from) || !bones.has(to)) continue;
    const a = bones.get(from).clone(),
      b = bones.get(to).clone(),
      way = b.clone().sub(a).normalize();
    a.addScaledVector(way, -0.05);
    b.addScaledVector(way, name === "neck" ? 0.1 : 0.05);
    const da = a.clone().sub(middle).dot(n),
      db = b.clone().sub(middle).dot(n);
    if (da * db > 0 || Math.abs(da - db) < 1e-9) continue;
    const hit = a.lerp(b, da / (da - db)).sub(middle),
      x = hit.dot(u),
      y = hit.dot(v);
    let inside = false;
    for (let i = 0, j = flat.length - 1; i < flat.length; j = i++)
      if (
        flat[i][1] > y !== flat[j][1] > y &&
        x <
          ((flat[j][0] - flat[i][0]) * (y - flat[i][1])) /
            (flat[j][1] - flat[i][1]) +
            flat[i][0]
      )
        inside = !inside;
    if (inside) return name;
  }
}
/** Metres of torn edge in a model's clothes, by level of detail. */
export function tears({ meshes, bones }) {
  return [0, 1, 2, 3].map(
    (l) =>
      +loops(meshes["cloth_lod" + l])
        .filter((q) => q.round > 0.03 && !through(q, bones))
        .reduce((s, q) => s + q.round, 0)
        .toFixed(2),
  );
}
// node scripts/inspect/mesh.mjs model.glb ... describes them; --check holds the show's own to limits.json, --accept writes them down.
if (process.argv[1]?.endsWith("mesh.mjs")) {
  const args = process.argv.slice(2),
    file = new URL("limits.json", import.meta.url);
  if (args.some((a) => /^--(check|accept)$/.test(a))) {
    const folder =
        args.find((a) => !a.startsWith("--")) ?? "public/models/humans",
      limits = JSON.parse(readFileSync(file, "utf8")),
      now = {},
      worse = [];
    for (const id of Object.keys(
      JSON.parse(readFileSync("assets/runway.json", "utf8")),
    )) {
      now[id] = tears(await readModel(`${folder}/${id}.glb`));
      now[id].forEach((m, l) => {
        if (m > (limits.tears?.[id]?.[l] ?? 0) + 0.02)
          worse.push(
            `${id} lod${l}: ${m} m of torn edge, the limit is ${limits.tears?.[id]?.[l] ?? 0}`,
          );
      });
    }
    if (args.includes("--accept"))
      writeFileSync(
        file,
        JSON.stringify({ ...limits, tears: now }, null, 1) + "\n",
      );
    else if (worse.length) {
      console.error("Clothes are torn:\n  " + worse.join("\n  "));
      process.exitCode = 1;
    } else console.log("Clothes: no new tears.");
  } else for (const name of args) await describe(name);
}
async function describe(file) {
  const { meshes, bones } = await readModel(file);
  console.log(file);
  for (let l = 0; l < 4; l++) {
    const all = loops(meshes["cloth_lod" + l]).map((q) => ({
      ...q,
      limb: through(q, bones),
    }));
    const tears = all.filter((q) => !q.limb && q.round > 0.03);
    console.log(
      "  lod",
      l,
      "tears",
      tears.length,
      tears.reduce((s, q) => s + q.round, 0).toFixed(2) + " m",
      "| openings",
      all
        .filter((q) => q.limb)
        .map((q) => `g${q.garment} ${q.limb} ${q.round.toFixed(2)}`)
        .join(", "),
    );
    if (!l)
      for (const q of tears.sort((a, b) => b.round - a.round).slice(0, 8)) {
        const c = q.points
          .reduce((s, p) => s.add(p), new T.Vector3())
          .divideScalar(q.points.length);
        console.log(
          `      g${q.garment} ${q.round.toFixed(2)} m at`,
          c
            .toArray()
            .map((x) => +x.toFixed(2))
            .join(),
        );
      }
  }
}

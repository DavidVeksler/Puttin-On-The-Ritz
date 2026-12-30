// node tools/hang.mjs <model.glb> [out.glb] [--longer <metres>]   Lets a top hang straight from the chest to the hips.
// For a top that was fitted to a body narrower than its trousers: it nips in at the waist and stands off at the hem. Sleeves, collar and trousers stay as they are.
import { NodeIO } from "@gltf-transform/core";
import {
  ALL_EXTENSIONS,
  EXTMeshoptCompression,
} from "@gltf-transform/extensions";
import { MeshoptDecoder, MeshoptEncoder } from "meshoptimizer";
import * as THREE from "three";

const args = process.argv.slice(2),
  at = args.indexOf("--longer"),
  LONGER = at < 0 ? 0 : Number(args.splice(at, 2)[1]),
  [from, to = from] = args;
const EASE = 0.013,
  CLEAR = 0.008,
  RELIEF = 0.5,
  WAYS = 72; // metres from the trousers at the hem, and anywhere; share of the old wrinkles that stays; directions round the body
await MeshoptDecoder.ready;
await MeshoptEncoder.ready;
const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({
    "meshopt.decoder": MeshoptDecoder,
    "meshopt.encoder": MeshoptEncoder,
  });
const doc = await io.read(from),
  nodes = doc.getRoot().listNodes(),
  smooth = (a, b, x) => {
    const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  };
const bare = (j) => j.getName().replace(/.*:/, "");
const joint_ = (joints, name) =>
  new THREE.Vector3().setFromMatrixPosition(
    new THREE.Matrix4().fromArray(
      joints.find((j) => bare(j) === name).getWorldMatrix(),
    ),
  );
/** Points in metres as the figure stands, their garment, and how far they belong to an arm. */
const read = (node) => {
  const prim = node.getMesh().listPrimitives()[0],
    skin = node.getSkin(),
    joints = skin.listJoints(),
    hips = joints.findIndex((j) => bare(j) === "Hips");
  const m = new THREE.Matrix4()
    .fromArray(joints[hips].getWorldMatrix())
    .multiply(
      new THREE.Matrix4().fromArray(
        skin.getInverseBindMatrices().getElement(hips, []),
      ),
    );
  const P = prim.getAttribute("POSITION"),
    W = prim.getAttribute("WEIGHTS_0"),
    J = prim.getAttribute("JOINTS_0"),
    U = prim.getAttribute("TEXCOORD_0"),
    arms = joints.map(
      (j) => /(Arm|Hand|Shoulder)/.test(bare(j)) && !/Shoulder/.test(bare(j)),
    );
  const points = Array.from({ length: P.getCount() }, (_, i) => {
    const w = W.getElement(i, []);
    return {
      p: new THREE.Vector3().fromArray(P.getElement(i, [])).applyMatrix4(m),
      part: Math.floor(U.getElement(i, [])[0] / 10 + 1e-4),
      arm: J.getElement(i, []).reduce((s, b, k) => s + (arms[b] ? w[k] : 0), 0),
    };
  });
  // Below the armpits the body of a top is a tube of its own: what hangs together with the hem there is not sleeve.
  const index = prim.getIndices().getArray(),
    first = new Map(),
    same = points.map((q, i) => {
      const k =
        q.p
          .toArray()
          .map((x) => Math.round(x * 2e4))
          .join() +
        "," +
        q.part;
      if (!first.has(k)) first.set(k, i);
      return first.get(k);
    }),
    base = points.reduce(
      (b, q, i) =>
        q.part === 0 && q.p.y < points[b].p.y && q.arm < 0.12 ? i : b,
      points.findIndex((q) => q.part === 0 && q.arm < 0.12),
    );
  let pit = 0,
    body = new Set();
  for (
    let y = joint_(joints, "Spine2").y + 0.06;
    y > points[base].p.y + 0.05 && !pit;
    y -= 0.005
  ) {
    const owner = points.map((_, i) => i),
      find = (i) => {
        while (owner[i] !== i) i = owner[i] = owner[owner[i]];
        return i;
      };
    for (let t = 0; t < index.length; t += 3) {
      const f = [0, 1, 2].map((k) => same[index[t + k]]);
      if (points[f[0]].part === 0 && f.every((i) => points[i].p.y < y)) {
        owner[find(f[1])] = find(f[0]);
        owner[find(f[2])] = find(f[0]);
      }
    }
    const mine = points.flatMap((q, i) =>
      q.part === 0 && find(same[i]) === find(same[base]) ? [i] : [],
    );
    if (mine.every((i) => points[i].arm < 0.8)) {
      pit = y;
      body = new Set(mine);
    }
  }
  points.forEach((q, i) => {
    q.body = body.has(i) ? smooth(0, 0.05, pit - q.p.y) : 0;
  });
  return { prim, joints, m, points, P, W, J, pit };
};
const levels = nodes
  .filter(
    (n) =>
      n.getMesh() &&
      /^cloth_lod/.test(
        /^cloth_lod/.test(n.getName()) ? n.getName() : n.getMesh().getName(),
      ),
  )
  .map((n) => ({
    name: /^cloth_lod/.test(n.getName()) ? n.getName() : n.getMesh().getName(),
    ...read(n),
  }))
  .sort((a, b) => a.name.localeCompare(b.name));
const full = levels[0],
  joint = (name) => joint_(full.joints, name);
const top = full.points.filter(
    (q) => q.part === 0 && (q.arm < 0.12 || q.body > 0),
  ),
  legs = full.points.filter((q) => q.part === 1),
  hem = Math.min(...top.map((q) => q.p.y)),
  chest = joint("Spine2").y + 0.02,
  low = hem - LONGER;

/** How far a set of points reaches from the axis in each direction at a height, closed over gaps and smoothed. */
const middle = (band) => {
  const b = new THREE.Box3().setFromPoints(band.map((q) => q.p));
  return b.getCenter(new THREE.Vector3());
};
const slice = (all, y, half) => all.filter((q) => Math.abs(q.p.y - y) < half);
const upper = middle(slice(top, chest, 0.02)),
  lower = middle(slice(legs, low, 0.02)),
  axis = (y) => {
    const t = Math.min(1.2, Math.max(0, (chest - y) / (chest - low)));
    return [
      upper.x + (lower.x - upper.x) * t,
      upper.z + (lower.z - upper.z) * t,
    ];
  };
const polar = (p) => {
  const [x, z] = axis(p.y);
  return {
    a: ((Math.atan2(p.x - x, p.z - z) / (2 * Math.PI)) * WAYS + WAYS) % WAYS,
    r: Math.hypot(p.x - x, p.z - z),
  };
};
const outline = (all, y, half, soft) => {
  const far = Array(WAYS).fill(0);
  for (const q of slice(all, y, half)) {
    const { a, r } = polar(q.p),
      i = Math.floor(a);
    far[i] = Math.max(far[i], r);
  }
  for (let i = 0; i < WAYS; i++)
    if (!far[i]) {
      let b = 1,
        c = 1;
      while (b < WAYS && !far[(i - b + WAYS) % WAYS]) b++;
      while (c < WAYS && !far[(i + c) % WAYS]) c++;
      far[i] = -(
        (far[(i - b + WAYS) % WAYS] * c + far[(i + c) % WAYS] * b) /
        (b + c)
      );
    }
  let line = far.map(Math.abs);
  for (let k = 0; k < soft; k++)
    line = line.map(
      (x, i) =>
        (line[(i + WAYS - 1) % WAYS] + 2 * x + line[(i + 1) % WAYS]) / 4,
    );
  return line;
};
const read_ = (line, a) => {
  const i = Math.floor(a - 0.5 + WAYS) % WAYS,
    f = (a - 0.5 + WAYS) % 1;
  return line[i] * (1 - f) + line[(i + 1) % WAYS] * f;
};
/** Cloth spans hollows: the outline of the tightest band round it. */
const taut = (line) => {
  const pts = line.map((r, i) => [
      Math.sin(((i + 0.5) / WAYS) * 2 * Math.PI) * r,
      Math.cos(((i + 0.5) / WAYS) * 2 * Math.PI) * r,
    ]),
    turn = (o, a, b) =>
      (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]),
    s = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]),
    half = (all) => {
      const h = [];
      for (const p of all) {
        while (h.length > 1 && turn(h.at(-2), h.at(-1), p) <= 0) h.pop();
        h.push(p);
      }
      return h.slice(0, -1);
    },
    hull = [...half(s), ...half(s.reverse())];
  return line.map((r, i) => {
    const d = [
      Math.sin(((i + 0.5) / WAYS) * 2 * Math.PI),
      Math.cos(((i + 0.5) / WAYS) * 2 * Math.PI),
    ];
    let best = r;
    hull.forEach((p, k) => {
      const q = hull[(k + 1) % hull.length],
        e = [q[0] - p[0], q[1] - p[1]],
        det = d[0] * -e[1] + d[1] * e[0];
      if (Math.abs(det) < 1e-9) return;
      const u = (p[0] * -e[1] + p[1] * e[0]) / det,
        v = (d[0] * p[1] - d[1] * p[0]) / det;
      if (u > 0 && v >= -1e-6 && v <= 1 + 1e-6) best = Math.max(best, u);
    });
    return best;
  });
};
const STEP = 0.01,
  rows = (all, a, b, half, soft) =>
    Array.from({ length: Math.ceil((b - a) / STEP) + 2 }, (_, k) =>
      outline(all, a + k * STEP, half, soft),
    ),
  row = (table, start, y, a) => {
    const v = Math.min(table.length - 1.001, Math.max(0, (y - start) / STEP)),
      i = Math.floor(v),
      f = v - i;
    return read_(table[i], a) * (1 - f) + read_(table[i + 1], a) * f;
  };
const was = rows(top, hem, chest, 0.012, 2),
  under = rows(legs, low - 0.02, chest, 0.015, 1),
  first = taut(outline(top, chest, 0.015, 4)),
  last = taut(outline(legs, low, 0.02, 3)).map((r) => r + EASE),
  waist = Math.max(...legs.map((q) => q.p.y)) - 0.015;
// The cloth passes the waistband on its way down, and the chest is no narrower than that.
const band = taut(outline(legs, waist - 0.01, 0.025, 4)).map((r) => r + CLEAR),
  breast = first.map((r, i) => Math.max(r, band[i] * 1.03)),
  pass = (chest - waist) / (chest - low),
  belt = breast.map((r, i) =>
    Math.max(r * (1 - pass) + last[i] * pass, band[i]),
  );
const moved = (q) => {
  if (q.part !== 0 || q.p.y >= chest) return null;
  const share = Math.max(1 - smooth(0.12, 0.45, q.arm), q.body);
  if (!share) return null;
  const t = (chest - q.p.y) / (chest - hem),
    y = q.p.y - LONGER * t ** 1.4,
    { a, r } = polar(q.p),
    s = (chest - y) / (chest - low),
    wrinkle =
      Math.min(0.004, Math.max(-0.006, r - row(was, hem, q.p.y, a))) * RELIEF;
  let want =
    s < pass
      ? read_(breast, a) * (1 - s / pass) + (read_(belt, a) * s) / pass
      : (read_(belt, a) * (1 - s) + read_(last, a) * (s - pass)) / (1 - pass);
  if (y < waist) want = Math.max(want, row(under, low - 0.02, y, a) + CLEAR);
  const turn = (a / WAYS) * 2 * Math.PI,
    [x, z] = axis(y),
    k = smooth(0, 0.3, t),
    goal = new THREE.Vector3(
      x + Math.sin(turn) * (want + wrinkle),
      y,
      z + Math.cos(turn) * (want + wrinkle),
    ),
    here = q.p.clone();
  here.y = y;
  return {
    p: q.p.clone().lerp(here.lerp(goal, k), share),
    s: share * smooth(0.35, 1, s),
  };
};
// The part that lies on the hips goes with them as the trousers do.
const outer = legs
  .filter((q) => q.p.y > low - 0.03 && q.p.y < waist)
  .map((q) => ({ q, i: full.points.indexOf(q) }));
const hipWeights = (p) => {
  const near = outer
      .map((o) => ({ o, d: o.q.p.distanceToSquared(p) }))
      .sort((a, b) => a.d - b.d)
      .slice(0, 10),
    sum = new Map();
  for (const { o, d } of near) {
    const w = full.W.getElement(o.i, []);
    full.J.getElement(o.i, []).forEach((b, k) =>
      sum.set(
        full.joints[b],
        (sum.get(full.joints[b]) ?? 0) + w[k] / (d + 1e-5),
      ),
    );
  }
  const all = [...sum.values()].reduce((a, b) => a + b, 0);
  return new Map([...sum].map(([b, w]) => [b, w / all]));
};
for (const L of levels) {
  const back = L.m.clone().invert(),
    N = L.prim.getAttribute("NORMAL"),
    index = L.prim.getIndices().getArray(),
    key = (q) =>
      q.p
        .toArray()
        .map((x) => Math.round(x * 2e4))
        .join() +
      "," +
      q.part,
    keys = L.points.map(key),
    result = L.points.map(moved),
    place = L.points.map((q, i) => result[i]?.p ?? q.p),
    sum = new Map(),
    old = new Map();
  const add = (all, map) => {
    for (let t = 0; t < index.length; t += 3) {
      const [a, b, c] = [index[t], index[t + 1], index[t + 2]];
      if (L.points[a].part !== 0) continue;
      const n = all(b)
        .clone()
        .sub(all(a))
        .cross(all(c).clone().sub(all(a)));
      for (const v of [a, b, c])
        map.has(keys[v])
          ? map.get(keys[v]).add(n)
          : map.set(keys[v], n.clone());
    }
  };
  add((i) => place[i], sum);
  add((i) => L.points[i].p, old);
  const flip = new THREE.Matrix3().getNormalMatrix(back),
    home = new THREE.Matrix3().getNormalMatrix(L.m);
  let count = 0,
    most = 0;
  L.points.forEach((q, i) => {
    if (q.part !== 0 || !sum.has(keys[i])) return;
    const n0 = old.get(keys[i]).clone().normalize(),
      n1 = sum.get(keys[i]).clone().normalize(),
      swing = new THREE.Quaternion().setFromUnitVectors(n0, n1),
      before = N.getElement(i, []),
      n = new THREE.Vector3()
        .fromArray(before)
        .applyMatrix3(home)
        .normalize()
        .applyQuaternion(swing);
    if (n0.dot(n1) < 0.99999) {
      n.applyMatrix3(flip).normalize();
      N.setElement(
        i,
        before.length > 3 ? [...n.toArray(), before[3]] : n.toArray(),
      );
    }
    const r = result[i];
    if (!r) return;
    count++;
    most = Math.max(most, r.p.distanceTo(q.p));
    const local = r.p.clone().applyMatrix4(back).toArray();
    if (local.some((x) => Math.abs(x) > 1))
      throw new Error("beyond the range of the mesh");
    L.P.setElement(i, local);
    if (r.s > 0) {
      const mix = new Map(),
        w = L.W.getElement(i, []);
      L.J.getElement(i, []).forEach((b, k) =>
        mix.set(L.joints[b], (mix.get(L.joints[b]) ?? 0) + w[k] * (1 - r.s)),
      );
      for (const [b, x] of hipWeights(r.p))
        mix.set(b, (mix.get(b) ?? 0) + x * r.s);
      const best = [...mix].sort((a, b) => b[1] - a[1]).slice(0, 4),
        all = best.reduce((s, x) => s + x[1], 0);
      while (best.length < 4) best.push([L.joints[0], 0]);
      L.J.setElement(
        i,
        best.map((x) => L.joints.indexOf(x[0])),
      );
      L.W.setElement(
        i,
        best.map((x) => x[1] / all),
      );
    }
  });
  // The shade baked into the old fold goes with it.
  const C = L.prim.getAttribute("COLOR_0"),
    near = new Map(),
    tone = new Map(),
    soft = new Set();
  L.points.forEach((q, i) => {
    if (q.part !== 0) return;
    tone.set(keys[i], C.getElement(i, [])[0]);
    if (
      result[i] &&
      Math.min(q.body, smooth(0, 0.3, (chest - q.p.y) / (chest - hem))) > 0.5
    )
      soft.add(keys[i]);
  });
  for (let t = 0; t < index.length; t += 3)
    for (let k = 0; k < 3; k++) {
      const a = keys[index[t + k]],
        b = keys[index[t + ((k + 1) % 3)]];
      if (soft.has(a)) near.set(a, (near.get(a) ?? new Set()).add(b));
      if (soft.has(b)) near.set(b, (near.get(b) ?? new Set()).add(a));
    }
  for (let r = 0; r < 60; r++)
    for (const [v, ring] of near)
      tone.set(
        v,
        (tone.get(v) +
          [...ring].reduce((s, n) => s + tone.get(n), 0) / ring.size) /
          2,
      );
  L.points.forEach((q, i) => {
    if (!soft.has(keys[i])) return;
    const c = C.getElement(i, []);
    c[0] = tone.get(keys[i]);
    C.setElement(i, c);
  });
  console.log(
    L.name,
    "moved",
    count,
    "points, most",
    (most * 1000).toFixed(0),
    "mm, armpit",
    L.pit.toFixed(3),
    "hem",
    hem.toFixed(3),
    "to",
    low.toFixed(3),
  );
}
doc
  .createExtension(EXTMeshoptCompression)
  .setRequired(true)
  .setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });
await io.write(to, doc);

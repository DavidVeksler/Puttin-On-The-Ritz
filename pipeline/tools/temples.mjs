// node tools/temples.mjs <model.glb> [out.glb]   Regrows the hair in front of and over the ears of a finished short cut.
// The cuts `short` and `parted` lay wide, short cards straight back on the temple, which read as blocks. In their place come fine strands that grow down, thinning to the edge.
// Only cards rooted there are touched. A model it has done is left alone.
import { NodeIO } from "@gltf-transform/core";
import {
  ALL_EXTENSIONS,
  EXTMeshoptCompression,
} from "@gltf-transform/extensions";
import { MeshoptDecoder, MeshoptEncoder } from "meshoptimizer";
import * as THREE from "three";

const [from, to = from] = process.argv.slice(2);
await MeshoptDecoder.ready;
await MeshoptEncoder.ready;
const io = new NodeIO()
  .registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({
    "meshopt.decoder": MeshoptDecoder,
    "meshopt.encoder": MeshoptEncoder,
  });
const doc = await io.read(from);

const table = (rows) => (a) => {
  let i = 1;
  while (i < rows.length - 1 && rows[i][0] < a) i++;
  const [[a0, y0], [a1, y1]] = [rows[i - 1], rows[i]];
  return y0 + (y1 - y0) * Math.min(1, Math.max(0, (a - a0) / (a1 - a0)));
};
const smooth = (a, b, x) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
// Degrees from the face, metres over the eyes. LINE is where the painted scalp ends (hair.py, TEMPLE), then behind the ear; REACH how far over it the strands are rooted.
const LINE = table([
  [44, 0.054],
  [48, 0.036],
  [54, 0.016],
  [60, -0.004],
  [65, -0.018],
  [70, -0.023],
  [79, -0.022],
  [84, -0.012],
  [89, 0.0],
  [98, 0.003],
  [106, -0.008],
  [112, -0.02],
]);
const REACH = table([
  [44, 0.022],
  [50, 0.034],
  [58, 0.04],
  [70, 0.046],
  [80, 0.045],
  [90, 0.034],
  [98, 0.03],
  [112, 0.026],
]);
const FIRST = 45,
  LAST = 111,
  STEP = 0.002;
// The levels of detail as in hair-cut.ts: share of the strands, width, points along each.
const LEVELS = [
  { keep: 1, wide: 1, rows: 5 },
  { keep: 0.5, wide: 1.45, rows: 4 },
  { keep: 0.22, wide: 2.1, rows: 3 },
  { keep: 0.07, wide: 3.6, rows: 3 },
];

const nodes = doc.getRoot().listNodes(),
  named = (name) =>
    nodes.find(
      (n) =>
        n.getMesh() && (n.getName() === name || n.getMesh().getName() === name),
    );
/** From a mesh's whole numbers to metres in the head's own axes: x to the person's left, y up, z ahead. */
const headOf = (node) => {
  const skin = node.getSkin(),
    joints = skin.listJoints(),
    i = joints.findIndex((j) => /(^|:)Head$/.test(j.getName())),
    size = new THREE.Vector3().setFromMatrixScale(
      new THREE.Matrix4().fromArray(joints[i].getWorldMatrix()),
    );
  return new THREE.Matrix4()
    .makeScale(size.x, size.y, size.z)
    .multiply(
      new THREE.Matrix4().fromArray(
        skin.getInverseBindMatrices().getElement(i, []),
      ),
    );
};
const pointsOf = (node) => {
  const P = node.getMesh().listPrimitives()[0].getAttribute("POSITION"),
    m = headOf(node);
  return Array.from({ length: P.getCount() }, (_, i) =>
    new THREE.Vector3().fromArray(P.getElement(i, [])).applyMatrix4(m),
  );
};
const eyes = pointsOf(named("eyes_lod0")),
  mean = (all) =>
    all
      .reduce((s, p) => s.add(p), new THREE.Vector3())
      .divideScalar(all.length);
const middle = mean(eyes.filter((p) => p.x > 0))
    .add(mean(eyes.filter((p) => p.x < 0)))
    .multiplyScalar(0.5),
  centre = middle.clone().add(new THREE.Vector3(0, 0.04, -0.088));
const placeOf = (p) => {
  const x = p.x - centre.x,
    z = p.z - centre.z;
  return {
    a: (Math.atan2(Math.abs(x), z) * 180) / Math.PI,
    y: p.y - middle.y,
    side: Math.sign(x),
  };
};

// The scalp as a radius over azimuth and height, seen from inside, so that the ear does not count.
const scalp = named("skin_lod0"),
  q = pointsOf(scalp),
  tri = scalp.getMesh().listPrimitives()[0].getIndices().getArray(),
  faces = [];
for (let i = 0; i < tri.length; i += 3) {
  const t = [q[tri[i]], q[tri[i + 1]], q[tri[i + 2]]];
  if (
    t.every(
      (p) => Math.abs(p.y - middle.y) < 0.12 && Math.abs(p.x - centre.x) > 0.03,
    )
  )
    faces.push(t);
}
const AZ = 40,
  UP = 40,
  ears = [],
  radius = [-1, 1].map((side) => {
    const ray = new THREE.Ray(),
      hit = new THREE.Vector3(),
      field = [],
      outer = [];
    for (let j = 0; j < UP; j++)
      for (let i = 0; i < AZ; i++) {
        const a = ((38 + (82 * i) / (AZ - 1)) * Math.PI) / 180;
        ray.origin.set(
          centre.x,
          middle.y - 0.045 + (0.13 * j) / (UP - 1),
          centre.z,
        );
        ray.direction.set(Math.sin(a) * side, 0, Math.cos(a));
        let near = Infinity,
          far = 0;
        for (const [u, v, w] of faces)
          if (ray.intersectTriangle(u, v, w, false, hit)) {
            const d = hit.distanceTo(ray.origin);
            if (d > 0.055) {
              near = Math.min(near, d);
              if (d < 0.13) far = Math.max(far, d);
            }
          }
        outer.push(far);
        field.push(near < 0.13 ? near : 0.078);
      }
    // Upwards the head changes by a millimetre over a centimetre. Where it steps in by more, the ear ends; under that the scalp is as wide as just over it.
    ears.push(
      Array.from({ length: AZ }, (_, i) => {
        let last = -1;
        if ((82 * i) / (AZ - 1) > 36)
          for (let j = 0; j < 22; j++)
            if (outer[j * AZ + i] > outer[(j + 2) * AZ + i] + 0.0025) last = j;
        for (let j = 0; j <= last + 1; j++)
          field[j * AZ + i] = Math.min(
            field[j * AZ + i],
            field[(last + 3) * AZ + i],
          );
        return last < 0 ? -1 : (0.13 * last) / (UP - 1) - 0.045;
      }),
    );
    const spread = field.slice(),
      at = (i, j) =>
        field[
          Math.min(UP - 1, Math.max(0, j)) * AZ +
            Math.min(AZ - 1, Math.max(0, i))
        ];
    for (let j = 0; j < UP; j++)
      for (let i = 0; i < AZ; i++) {
        const s = [
          at(i, j),
          at(i - 1, j),
          at(i + 1, j),
          at(i, j - 1),
          at(i, j + 1),
        ].sort((x, y) => x - y);
        spread[j * AZ + i] = (s[1] + s[2] + s[3]) / 3;
      }
    return spread;
  });
const surface = (side, a, y, over) => {
  const i = Math.min(AZ - 1.001, Math.max(0, ((a - 38) / 82) * (AZ - 1))),
    j = Math.min(UP - 1.001, Math.max(0, ((y + 0.045) / 0.13) * (UP - 1))),
    I = Math.floor(i),
    J = Math.floor(j),
    f = radius[side < 0 ? 0 : 1],
    u = i - I,
    v = j - J,
    k = J * AZ + I;
  const r =
      (f[k] * (1 - u) + f[k + 1] * u) * (1 - v) +
      (f[k + AZ] * (1 - u) + f[k + AZ + 1] * u) * v +
      over,
    t = (a * Math.PI) / 180;
  return new THREE.Vector3(
    centre.x + Math.sin(t) * r * side,
    middle.y + y,
    centre.z + Math.cos(t) * r,
  );
};
/** The lower edge of the hair: it goes round this person's own ear. */
const EDGE = (a, side) => {
  const top = ears[side < 0 ? 0 : 1],
    i = Math.min(AZ - 1.001, Math.max(0, ((a - 38) / 82) * (AZ - 1))),
    I = Math.floor(i);
  return Math.max(LINE(a), top[I] + 0.0015, top[I + 1] + 0.0015);
};
const outward = (side, a, y) => {
  const d = 1.5,
    h = 0.004,
    u = surface(side, a + d, y, 0).sub(surface(side, a - d, y, 0)),
    v = surface(side, a, y + h, 0).sub(surface(side, a, y - h, 0));
  return u.cross(v).multiplyScalar(side).normalize();
};

// Strands, the same for every level: rooted on an uneven grid, growing down and a little back, closer to straight down in front of the ear.
let seed = 7;
const random = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  },
  about = (x, y) => x + (y - x) * random();
const strands = [];
for (const side of [-1, 1])
  for (let a = FIRST; a < LAST; a += ((STEP / 0.08) * 180) / Math.PI)
    for (let d = 0; d < 0.046; d += STEP) {
      const a0 = a + about(-1, 1) * 0.9,
        over = d + about(-1, 1) * STEP * 0.7,
        low =
          EDGE(a0, side) +
          0.0012 * Math.sin(a0 * 0.9 + side) +
          0.0008 * Math.sin(a0 * 2.3);
      if (
        over < 0 ||
        over > REACH(a0) ||
        random() > 0.45 + 0.55 * smooth(0, 0.007, over)
      )
        continue;
      const front = 1 - smooth(50, 66, a0),
        ear = smooth(80, 90, a0),
        length = about(0.01, 0.016) * (0.55 + 0.45 * smooth(0, 0.01, over)),
        back = about(0.1, 0.34) + 0.55 * front,
        lift = about(0.0008, 0.0026) * (0.4 + 0.6 * smooth(0, 0.012, over)),
        bend = about(-0.25, 0.25),
        path = [],
        out = [];
      let x = a0,
        y = low + over;
      for (let k = 0; k < 9; k++) {
        const f = k / 8;
        path.push(
          surface(
            side,
            x,
            y,
            0.0009 + lift * Math.sin(Math.PI * Math.min(1, f * 0.9)) ** 0.7,
          ),
        );
        out.push(outward(side, x, y));
        // Strands end on the edge, not past it; over the ear they turn back along its rim.
        const stop = smooth(0.0015, -0.0025, y - EDGE(x, side)),
          way = back + bend * f + stop * (0.6 + 1.6 * ear),
          size = Math.hypot(way, 1 - 0.7 * stop),
          step = length / 8;
        x += ((((way / size) * step) / 0.08) * 180) / Math.PI;
        y -= ((1 - 0.7 * stop) / size) * step;
      }
      strands.push({
        path,
        out,
        half: about(0.0007, 0.0013) * (0.7 + 0.3 * smooth(0, 0.008, over)),
        column: Math.floor(random() * 8),
        pick: random(),
      });
    }
const oct = (d) => {
  const s = Math.abs(d.x) + Math.abs(d.y) + Math.abs(d.z);
  let x = d.x / s,
    y = d.y / s;
  if (d.z < 0)
    [x, y] = [
      (1 - Math.abs(y)) * (x >= 0 ? 1 : -1),
      (1 - Math.abs(x)) * (y >= 0 ? 1 : -1),
    ];
  return [x / 2 + 0.5, y / 2 + 0.5];
};

let done = 0;
LEVELS.forEach((L, level) => {
  const node = named(`hair_lod${level}`),
    mesh = node?.getMesh();
  if (!mesh || mesh.getExtras().temples) return;
  const prim = mesh.listPrimitives()[0],
    old = prim.getIndices().getArray(),
    at = pointsOf(node),
    uv = prim.getAttribute("TEXCOORD_0"),
    bake = prim.getAttribute("COLOR_0"),
    count = at.length;
  const owner = Int32Array.from({ length: count }, (_, i) => i),
    find = (i) => {
      while (owner[i] !== i) i = owner[i] = owner[owner[i]];
      return i;
    };
  for (let i = 0; i < old.length; i += 3) {
    const a = find(old[i]);
    owner[find(old[i + 1])] = a;
    owner[find(old[i + 2])] = find(a);
  }
  const cards = new Map();
  for (let i = 0; i < count; i++) {
    const c = find(i);
    if (!cards.has(c)) cards.set(c, []);
    cards.get(c).push(i);
  }
  const gone = new Set(),
    sky = [];
  for (const [id, all] of cards) {
    if (all.length > 40) continue; // the coat under the cards
    const row = (f) =>
        mean(
          all
            .filter((i) => Math.abs(uv.getElement(i, [])[1] - f) < 0.01)
            .map((i) => at[i]),
        ),
      root = placeOf(row(0)),
      tip = placeOf(row(1)),
      over = root.y - EDGE(root.a, root.side);
    if (root.a < FIRST - 2 || root.a > LAST || over > REACH(root.a) + 0.004)
      continue;
    // Of the cards at the upper limit, those that hang down stay and cover the new roots; the ones combed straight back go.
    const down = (root.y - tip.y) / row(0).distanceTo(row(1));
    if (over < REACH(root.a) - 0.008 || down < 0.6) {
      gone.add(id);
      for (const i of all) sky.push(bake.getElement(i, [])[0]);
    }
  }
  sky.sort((a, b) => a - b);
  const light = sky[Math.floor(sky.length * 0.6)] ?? 0.7;
  const kept = [];
  for (let i = 0; i < old.length; i += 3)
    if (!gone.has(find(old[i]))) kept.push(old[i], old[i + 1], old[i + 2]);
  const remap = new Map(),
    source = [];
  for (const i of kept)
    if (!remap.has(i)) {
      remap.set(i, source.length);
      source.push(i);
    }
  const index = kept.map((i) => remap.get(i)),
    fresh = {
      POSITION: [],
      NORMAL: [],
      TEXCOORD_0: [],
      TEXCOORD_1: [],
      TEXCOORD_2: [],
      COLOR_0: [],
    },
    home = headOf(node).invert(),
    turn = new THREE.Matrix3().getNormalMatrix(home),
    way = (v) => v.clone().applyMatrix3(turn).normalize();
  let added = 0;
  for (const s of strands) {
    if (s.pick >= L.keep) continue;
    const base = source.length + added,
      n = L.rows,
      pts = Array.from({ length: n }, (_, k) => {
        const x = (k / (n - 1)) * 8,
          i = Math.min(7, Math.floor(x));
        return s.path[i].clone().lerp(s.path[i + 1], x - i);
      });
    for (let k = 0; k < n; k++) {
      const f = k / (n - 1),
        thin = 0.3 + 0.7 * smooth(0, 0.3, f) - 0.45 * smooth(0.5, 1, f),
        o = s.out[Math.round(f * 8)],
        along = pts[Math.min(n - 1, k + 1)]
          .clone()
          .sub(pts[Math.max(0, k - 1)])
          .normalize(),
        across = along.clone().cross(o).normalize();
      for (const e of [-1, 1]) {
        fresh.POSITION.push(
          pts[k]
            .clone()
            .addScaledVector(across, e * s.half * L.wide * thin)
            .applyMatrix4(home)
            .toArray(),
        );
        fresh.NORMAL.push(
          way(
            o
              .clone()
              .addScaledVector(across, 0.35 * e)
              .normalize(),
          ).toArray(),
        );
        fresh.TEXCOORD_0.push([(s.column + (e < 0 ? 0.02 : 0.98)) / 8, f]);
        fresh.TEXCOORD_1.push(oct(way(o)));
        fresh.TEXCOORD_2.push(oct(way(along)));
        fresh.COLOR_0.push([light, 0.4, f, 1]);
      }
      if (k) {
        const a = base + k * 2;
        index.push(a - 2, a - 1, a, a, a - 1, a + 1);
      }
    }
    added += n * 2;
  }
  const model = source.find(
    (i) => prim.getAttribute("WEIGHTS_0").getElement(i, [])[0] > 0.99,
  );
  for (const name of prim.listSemantics()) {
    const a = prim.getAttribute(name),
      size = a.getElementSize(),
      array = a.getArray(),
      made = new array.constructor((source.length + added) * size);
    source.forEach((i, k) => {
      for (let c = 0; c < size; c++) made[k * size + c] = array[i * size + c];
    });
    a.setArray(made);
    const limit = name === "POSITION" ? 1 : Infinity;
    for (let k = 0; k < added; k++) {
      const to_ = source.length + k;
      if (!fresh[name])
        for (let c = 0; c < size; c++)
          made[to_ * size + c] = array[model * size + c];
      else {
        const v = fresh[name][k];
        if (v.some((x) => Math.abs(x) > limit))
          throw new Error(`${name} beyond the range of the mesh`);
        a.setElement(to_, v);
      }
    }
  }
  prim
    .getIndices()
    .setArray(
      source.length + added > 65535
        ? new Uint32Array(index)
        : new Uint16Array(index),
    );
  mesh.setExtras({ ...mesh.getExtras(), temples: "grown" });
  done++;
  console.log(
    `hair_lod${level}`,
    "cards out",
    gone.size,
    "strands in",
    added / L.rows / 2,
    "triangles",
    old.length / 3,
    "to",
    index.length / 3,
  );
});
if (done) {
  doc
    .createExtension(EXTMeshoptCompression)
    .setRequired(true)
    .setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });
  await io.write(to, doc);
}

// The clothing bench, driven by scripts/inspect/open.mjs. It poses the show's own cast with the show's own choreography at a held instant.
import * as T from "three";
import { company, cast, beat, blocking } from "../../src/show";
import { stages } from "./stages.js";

const canvas = document.querySelector("canvas");
const renderer = new T.WebGLRenderer({
  canvas,
  antialias: !new URLSearchParams(location.search).has("flat"),
  preserveDrawingBuffer: true,
});
renderer.toneMapping = T.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = T.PCFShadowMap;
const scene = new T.Scene(),
  camera = new T.PerspectiveCamera(20, 1, 0.05, 60);
scene.add(new T.HemisphereLight(0xfff3ef, 0xc0caff, 1.3));
const lamp = new T.Group(),
  key = new T.DirectionalLight(0xffe5c5, 2.4),
  fill = new T.DirectionalLight(0xb4d5ff, 1);
key.position.set(1.6, 2.2, 3);
fill.position.set(-2.5, 1.5, 1.5);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
Object.assign(key.shadow.camera, {
  left: -1.3,
  right: 1.3,
  top: 1.3,
  bottom: -1.3,
});
key.shadow.normalBias = 0.004;
key.shadow.bias = -0.00025;
lamp.add(key, key.target, fill, fill.target);
scene.add(lamp);
// Before the show hands the geometry to the GPU and lets go of it: skin that no garment is over by right, as a hand before a dress is no tear in it.
async function prepare(figure) {
  figure.traverse((mesh) => {
    if (!mesh.isSkinnedMesh) return;
    mesh.castShadow = true;
    const { skinIndex, skinWeight } = mesh.geometry.attributes,
      n = skinIndex.count,
      bare = new Float32Array(n);
    const own = mesh.skeleton.bones.map((b) =>
      /Head|Neck|ForeArm|Hand|Eye|Jaw/.test(b.name),
    );
    for (let v = 0; v < n; v++)
      for (let k = 0; k < 4; k++)
        if (own[skinIndex.getComponent(v, k)])
          bare[v] += skinWeight.getComponent(v, k);
    mesh.geometry.setAttribute("bare", new T.BufferAttribute(bare, 1));
  });
}
const { add, update, actors } = company(scene, renderer, {
  prepare,
  workers: 2,
});

// Flat codes for the detector. Red: 40 skin of the trunk and legs, 60 head, forearms and hands, 80 hair and eyes, 120 + 20 x garment. Green: 255 where the outside of the cloth shows, 0 for its inside.
const code = (part) => {
  const m = new T.MeshBasicMaterial({ side: T.DoubleSide, toneMapped: false });
  m.onBeforeCompile = (s) => {
    s.vertexShader = s.vertexShader
      .replace(
        "#include <common>",
        "#include <common>\nattribute float bare;\nvarying float vPart;",
      )
      .replace(
        "#include <begin_vertex>",
        part === "skin"
          ? "#include <begin_vertex>\nvPart = bare;"
          : "#include <begin_vertex>\nvPart = uv.x;",
      );
    s.fragmentShader = s.fragmentShader
      .replace("#include <common>", "#include <common>\nvarying float vPart;")
      .replace(
        "#include <colorspace_fragment>",
        part === "cloth"
          ? "gl_FragColor = vec4( ( 120.0 + 20.0 * clamp( floor( vPart / 10.0 + 0.0001 ), 0.0, 4.0 ) ) / 255.0, gl_FrontFacing ? 1.0 : 0.0, 1.0, 1.0 );"
          : `gl_FragColor = vec4( ${part === "skin" ? "( vPart > 0.5 ? 60.0 : 40.0 )" : "80.0"} / 255.0, 1.0, 0.0, 1.0 );`,
      );
  };
  m.defines = { USE_UV: "" };
  m.customProgramCacheKey = () => "inspect-" + part;
  return m;
};
const codes = {
  skin: code("skin"),
  cloth: code("cloth"),
  other: code("other"),
};
const wire = new T.MeshBasicMaterial({ wireframe: true, color: 0x111111 });

const views = { front: 0, left: 90, back: 180, right: 270 };
async function load(id) {
  const i = cast.findIndex((c) => c[0] === id);
  if (!actors[i]) {
    await add(i);
  }
  return i;
}
/** Holds one look at a stage and a point of its span, seen from an angle that turns with the body. */
async function shoot({
  id,
  stage = "street",
  at = 0,
  view = "front",
  level = 0,
  pass = "beauty",
  y = 0.88,
  tall = 1.95,
  x = 0,
  w = 700,
  h = 1000,
  pitch = 0,
  part,
}) {
  const i = await load(id),
    [from, to] = stages[stage],
    t = from + (to - from) * at,
    p = blocking(t);
  actors.forEach((a, k) => k !== i && a && (a.hero.group.visible = false));
  renderer.setPixelRatio(1);
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  const yaw =
    p.yaw + T.MathUtils.degToRad(typeof view === "number" ? view : views[view]);
  const away = tall / 2 / Math.tan(T.MathUtils.degToRad(camera.fov / 2)),
    c = Math.cos(pitch);
  const target = new T.Vector3(
    p.at.x + x * Math.cos(yaw),
    y,
    p.at.z - x * Math.sin(yaw),
  );
  camera.position
    .set(Math.sin(yaw) * c, Math.sin(pitch), Math.cos(yaw) * c)
    .multiplyScalar(away)
    .add(target);
  camera.lookAt(target);
  lamp.position.set(p.at.x, 0.9, p.at.z);
  lamp.rotation.y = yaw;
  const others = actors.map((a) => a);
  others.forEach((_, k) => k !== i && delete actors[k]);
  update(i * beat + t, camera, h, level ?? undefined);
  others.forEach((a, k) => (actors[k] = a));
  const { hero } = actors[i],
    kept = hero.meshes.map((m) => [m.mesh, m.mesh.material, m.mesh.visible]);
  const flat = pass === "code" || pass === "wire";
  if (hero.shade) hero.shade.visible = false;
  for (const m of hero.meshes) {
    if (part && m.part !== part) m.mesh.visible = false;
    if (pass === "code") {
      m.mesh.material = codes[m.part] || codes.other;
      if (m.part === "tears" || m.part === "fibres") m.mesh.visible = false;
    }
  }
  const whistle = hero.whistle?.group.visible;
  if (flat && hero.whistle) hero.whistle.group.visible = false;
  scene.background = new T.Color(pass === "code" ? 0x000000 : 0xff00ff);
  renderer.toneMapping =
    pass === "code" ? T.NoToneMapping : T.ACESFilmicToneMapping;
  renderer.render(scene, camera);
  if (pass === "wire") {
    renderer.autoClear = false;
    scene.background = null;
    for (const m of hero.meshes) m.mesh.material = wire;
    renderer.render(scene, camera);
    renderer.autoClear = true;
  }
  for (const [mesh, material] of kept) mesh.material = material;
  if (hero.whistle) hero.whistle.group.visible = whistle;
  return { t, level: hero.level };
}
/** Faults of a held instant, in thousandths of the figure's own pixels. */
async function faults(options) {
  const { data, width, height, ...said } = await pixels({
    w: 420,
    h: 760,
    y: 0.86,
    tall: 1.8,
    ...options,
    pass: "code",
  });
  const n = width * height,
    kind = new Uint8Array(n);
  let figure = 0,
    inside = 0;
  for (let i = 0; i < n; i++) {
    const r = data[i * 4],
      g = data[i * 4 + 1],
      b = data[i * 4 + 2];
    // 0 background, 1 body skin, 2 head and hands, 3 hair and eyes, 4 cloth, 5 its inside
    kind[i] =
      r + g + b < 60
        ? 0
        : b > 127
          ? g > 127
            ? 4
            : 5
          : r < 50
            ? 1
            : r < 70
              ? 2
              : 3;
    if (kind[i]) figure++;
    if (kind[i] === 5) inside++;
  }
  // Islands of body skin, and of background, that cloth alone surrounds.
  const seen = new Uint8Array(n),
    spots = [];
  let skin = 0,
    hole = 0;
  for (let s = 0; s < n; s++) {
    if (seen[s] || kind[s] > 1) continue;
    const own = kind[s],
      todo = [s];
    let area = 0,
      cloth = 0,
      rim = 0,
      edge = false,
      x = 0,
      y = 0;
    seen[s] = 1;
    while (todo.length) {
      const i = todo.pop(),
        cx = i % width,
        cy = (i / width) | 0;
      area++;
      x += cx;
      y += cy;
      for (const [dx, dy] of [
        [1, 0],
        [-1, 0],
        [0, 1],
        [0, -1],
      ]) {
        const a = cx + dx,
          b = cy + dy;
        if (a < 0 || b < 0 || a >= width || b >= height) {
          edge = true;
          continue;
        }
        const j = b * width + a;
        if (kind[j] === own) {
          if (!seen[j]) {
            seen[j] = 1;
            todo.push(j);
          }
        } else {
          rim++;
          if (kind[j] > 3) cloth++;
        }
      }
    }
    if (edge || area < 4 || cloth < 0.97 * rim) continue;
    if (own) skin += area;
    else hole += area;
    spots.push([
      own ? "skin" : "gap",
      area,
      Math.round(x / area),
      height - Math.round(y / area),
    ]);
  }
  const of = (v) => +((1000 * v) / figure).toFixed(2);
  return {
    ...said,
    skin: of(skin),
    gap: of(hole),
    inside: of(inside),
    spots: spots.sort((a, b) => b[1] - a[1]).slice(0, 3),
  };
}
async function pixels(options) {
  const said = await shoot(options),
    gl = renderer.getContext(),
    { width, height } = canvas;
  const data = new Uint8Array(width * height * 4);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, data);
  return { ...said, width, height, data };
}
window.bench = {
  shoot,
  pixels,
  faults,
  load,
  cast,
  actors,
  T,
  scene,
  camera,
  renderer,
};

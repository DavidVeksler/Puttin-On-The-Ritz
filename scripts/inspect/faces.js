// The portrait bench, driven by scripts/inspect/portraits.mjs. The show's cast, choreography, lens and night, seen from chosen angles at a held instant.
import * as T from "three";
import { buildEnvironment } from "../../src/environment";
import { lights } from "../../src/lights";
import { lens } from "../../src/portrait";
import { company, cast, beat } from "../../src/show";
import spec from "../../assets/human-characters.json";

const canvas = document.querySelector("canvas");
const renderer = new T.WebGLRenderer({
  canvas,
  antialias: false,
  preserveDrawingBuffer: true,
});
renderer.toneMapping = T.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = T.PCFShadowMap;
renderer.shadowMap.autoUpdate = false;
const night = new T.Scene(),
  studio = new T.Scene(),
  camera = new T.PerspectiveCamera(33, 1, 0.035, 200);
night.background = new T.Color(0x071328);
night.fog = new T.FogExp2(0x101932, 0.009);
lights(night);
const water = buildEnvironment(night);
// A plain room for diagnosis: a large soft front light, a weaker side and an even ground.
studio.background = new T.Color(0x777777);
studio.add(new T.HemisphereLight(0xffffff, 0xb0b0b0, 1.6));
for (const [power, x, y, z] of [
  [1.9, 1.2, 1.6, 3],
  [0.7, -3, 1, 1.5],
]) {
  const l = new T.DirectionalLight(0xffffff, power);
  l.position.set(x, y, z);
  studio.add(l);
}
const view = lens(renderer, night, camera),
  room = lens(renderer, studio, camera),
  { add, update, coarse, actors } = company(night, renderer, {
    prepare: async () => {},
    workers: 4,
  });
/**
 * Holds one person at `t` seconds from the front mark. `angle` is degrees round from the show's own close-up, `away` metres from the eyes
 * and `rise` metres above them. Without `away` the shot is the show's close-up. `on` names joints to look at instead of the eyes, for example
 * ["RightHand", "RightHandMiddle1"] or ["LeftFoot", "RightFoot"].
 */
async function shoot({
  id,
  t = 1.1,
  angle = 0,
  away,
  rise = 0,
  light = "night",
  w = 720,
  h = 720,
  fov = 33,
  level,
  only = true,
  on,
}) {
  const i = cast.findIndex((c) => c[0] === id),
    { height } = spec.characters[spec.characters[id].actor || id];
  if (!actors[i]) await add(i);
  await water.ready;
  renderer.setPixelRatio(1);
  renderer.setSize(w, h);
  camera.fov = fov;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  camera.position.set(0, height - 0.1, 0.34);
  camera.lookAt(0, height - 0.18, -0.57);
  camera.updateMatrixWorld();
  const others = actors.slice();
  if (only) others.forEach((_, k) => k !== i && delete actors[k]);
  const clock = i * beat + t;
  update(clock, camera, h, level);
  const { hero } = actors[i],
    scene = light === "night" ? night : studio;
  let focus = 0.91;
  if (away || angle || on) {
    hero.group.updateMatrixWorld(true);
    const eyes = new T.Vector3(),
      joints = on ?? ["Head"];
    for (const joint of joints)
      eyes.addScaledVector(
        hero.bones
          .get(joint)
          .getWorldPosition(new T.Vector3())
          .applyMatrix4(hero.group.matrixWorld),
        1 / joints.length,
      );
    if (!on) eyes.y += 0.093;
    const a = T.MathUtils.degToRad(angle),
      d = away ?? 0.8;
    camera.position
      .set(Math.sin(a), 0, Math.cos(a))
      .multiplyScalar(d)
      .add(eyes);
    camera.position.y += rise;
    camera.lookAt(eyes);
    camera.updateMatrixWorld();
    focus = d;
  }
  scene.add(hero.group);
  others.forEach((a, k) => a && k !== i && (a.hero.group.visible = false));
  water.tick(clock);
  // As the show does it: the shadows are drawn with the reflection, from the coarser figures.
  coarse(true);
  scene.updateMatrixWorld();
  renderer.shadowMap.needsUpdate = true;
  if (scene === night) water.reflect(renderer, camera);
  coarse(false);
  (scene === night ? view : room).draw(focus, 1, 1);
  night.add(hero.group);
  others.forEach((a, k) => (actors[k] = a));
}
/** Median milliseconds a held close-up takes, with the GPU waited for. */
async function time(shot, frames = 24) {
  const gl = renderer.getContext(),
    pixel = new Uint8Array(4),
    took = [];
  for (let f = 0; f < frames; f++) {
    const from = performance.now();
    await shoot({ ...shot, t: (shot.t ?? 1.1) + f * 0.02 });
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    if (f > 5) took.push(performance.now() - from);
  }
  return took.sort((a, b) => a - b)[took.length >> 1];
}
window.bench = { T, shoot, time, actors, cast, renderer };

import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { KTX2Loader } from "three/addons/loaders/KTX2Loader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { HeroHuman, loadHuman } from "./humans/hero";
import { HeroWalk, skirted } from "./humans/walk";

import spec from "../assets/human-characters.json";
import wardrobe from "../assets/runway.json";
export const cast = Object.entries(wardrobe).map(([id, outfit]) => [
  id,
  spec.characters[id].displayName,
  outfit,
]);
export const beat = 7.7,
  duration = beat * cast.length;
export const wrap = (t) => ((t % duration) + duration) % duration;
const curve = (points) =>
  new T.CatmullRomCurve3(points.map(([x, z]) => new T.Vector3(x, 0, z)));
const entry = curve([
  [-8.8, -13],
  [-3, -13],
  [-1.1, -12.94],
  [-0.46, -12.48],
  [-0.36, -11],
  [-0.36, -5],
  [-0.22, -2],
  [0, -0.57],
]);
const exit = curve([
  [0, -0.57],
  [0.74, -1.36],
  [0.85, -3],
  [0.85, -11],
  [0.99, -12.4],
  [1.65, -12.96],
  [3, -13],
  [8.8, -13],
]);
const smooth = (x, a, b) => T.MathUtils.smoothstep(x, a, b);
export const stop = 3.85;
// t is seconds from the front mark. Integrate a linear ramp into each stop.
export function blocking(t) {
  const back = t > stop,
    path = back ? exit : entry,
    elapsed = back ? t - stop : Math.max(-t, 0);
  const ramp = 0.54,
    d =
      1.22 * (elapsed < ramp ? elapsed ** 2 / (2 * ramp) : elapsed - ramp / 2);
  if (d > path.getLength()) return;
  const u = back ? d / path.getLength() : 1 - d / path.getLength();
  const at = path.getPointAt(u),
    dir = path.getTangentAt(u);
  let yaw = Math.atan2(dir.x, dir.z);
  if (back && yaw < 0) yaw += 2 * Math.PI;
  if (!back)
    yaw +=
      (-0.32 - yaw) * smooth(t, -0.42, 0.68) +
      0.52 * smooth(t, 1.15, 2.54) +
      2.18 * smooth(t, 2.76, stop);
  return {
    at,
    yaw,
    d: back ? d : -d,
    weight: smooth(elapsed, 0, ramp),
    parade: smooth(at.z, -12.95, -11.55),
  };
}
export function company(scene, renderer) {
  const basis = new KTX2Loader()
    .setTranscoderPath("/basis/")
    .setWorkerLimit(2)
    .detectSupport(renderer);
  const model = new GLTFLoader()
    .setMeshoptDecoder(MeshoptDecoder)
    .setKTX2Loader(basis);
  const maps = new Map(),
    actors = [];
  const assets = {
    model: (id) => model.loadAsync("/models/" + id + ".glb"),
    texture: (path, v) => {
      if (!maps.has(path))
        maps.set(path, basis.loadAsync("/" + path + "?v=" + v));
      return maps.get(path);
    },
  };
  async function add(i) {
    const id = cast[i][0],
      hero = new HeroHuman(id, await loadHuman(assets, id), {
        phase: i * 3.14,
      });
    const dress = skirted(id),
      walk = new HeroWalk(hero, { dress }),
      runway = new HeroWalk(hero, { dress, parade: true });
    hero.setShadows(true);
    hero.group.visible = false;
    scene.add(hero.group);
    // Models fitted in an open bind pose need planted feet and relaxed arms at rest.
    const stance =
      spec.characters[id].pose === "open"
        ? new HeroWalk(hero, { dress, standing: true })
        : null;
    actors[i] = { hero, walk, runway, stance };
  }
  function update(clock, camera) {
    actors.forEach(({ hero, walk, runway, stance }, i) => {
      const t = wrap(clock - i * beat + duration / 2) - duration / 2;
      const p = blocking(t);
      hero.group.visible = !!p;
      if (!p) return;
      const { at, yaw, d, weight, parade } = p;
      hero.group.position.set(at.x, -hero.floor, at.z);
      hero.group.rotation.y = yaw;
      const distance = at.distanceTo(camera.position);
      hero.setLevel(
        hero.levelFor(distance, camera.fov, renderer.domElement.height * 0.65),
      );
      hero.setPixel(camera.fov, renderer.domElement.height);
      const cycle = d / (walk.period * walk.pace) + 0.03;
      hero.attend = {
        yaw: -yaw,
        up: -0.03,
        weight: (1 - weight) * (1 - smooth(t, 2.55, 2.95)) * 0.88,
      };
      hero.update(
        clock,
        true,
        (bones) => {
          if (stance && weight < 1) {
            stance.at(0)(bones);
            hero.step.share = 0;
          }
          if (parade < 1) walk.at(cycle)(bones);
          if (parade > 0) runway.at(cycle, weight * parade)(bones);
        },
        1 - weight,
      );
    });
  }
  return { add, update };
}

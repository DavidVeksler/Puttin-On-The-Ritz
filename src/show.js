import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { KTX2Loader } from "three/addons/loaders/KTX2Loader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";
import { HeroHuman, loadHuman } from "./humans/hero";
import { HeroWalk, skirted } from "./humans/walk";
import { nextTask } from "./kit-geometry";
import { clearSoles, nextSole } from "./contact";
import versions from "../assets/human-model-versions.json";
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
// Clumps of hair are most of a figure's triangles, so they keep their finest level
// for a figure this many pixels tall. Skin and clothes switch at LEVEL_PIXELS.
const HAIR_PIXELS = 620;
const eye = new T.Vector3();
// Frees the main-memory copy of data once the GPU has it.
function forget() {
  this.array = null;
}
function dropMips(map) {
  for (const level of map.mipmaps) level.data = null;
}
export function company(scene, renderer, { prepare, painted, workers }) {
  const basis = new KTX2Loader()
    .setTranscoderPath("/basis/")
    .setWorkerLimit(workers)
    .detectSupport(renderer);
  const model = new GLTFLoader()
    .setMeshoptDecoder(MeshoptDecoder)
    .setKTX2Loader(basis);
  // People share body skins, strand sheets and weaves. A map stays while anybody uses it.
  const maps = new Map(),
    actors = [];
  function take(path, v) {
    let map = maps.get(path);
    if (!map) {
      map = { users: 0, texture: basis.loadAsync("/" + path + "?v=" + v) };
      maps.set(path, map);
    }
    map.users++;
    return map.texture;
  }
  function release(path) {
    const map = maps.get(path);
    if (--map.users) return;
    maps.delete(path);
    map.texture.then(
      (texture) => texture.dispose(),
      () => {},
    );
  }
  async function add(i) {
    const id = cast[i][0],
      used = [];
    try {
      actors[i] = await build(i, id, used);
    } catch (error) {
      used.forEach(release);
      throw error;
    }
  }
  function remove(i) {
    const { hero, used } = actors[i];
    delete actors[i];
    scene.remove(hero.group);
    hero.dispose();
    used.forEach(release);
  }
  async function build(i, id, used) {
    const assets = {
      model: (name) =>
        model.loadAsync(
          "/models/" + name + ".glb?v=" + versions[name.split("/").pop()],
        ),
      texture: (path, v) => {
        used.push(path);
        return take(path, v);
      },
    };
    const human = await loadHuman(assets, id);
    await nextTask();
    const hero = new HeroHuman(id, human, { phase: i * 3.14 });
    await nextTask();
    const dress = skirted(id),
      walk = new HeroWalk(hero, { dress });
    await nextTask();
    const runway = new HeroWalk(hero, { dress, parade: true });
    await nextTask();
    hero.setShadows(true);
    // Baked for somebody who never moves. The floor shades itself under the soles (contact.js).
    if (hero.shade) {
      hero.group.remove(hero.shade);
      hero.shade.geometry.dispose();
      hero.shade = undefined;
    }
    hero.group.visible = false;
    // Models fitted in an open bind pose need planted feet and relaxed arms at rest.
    const stance =
      spec.characters[id].pose === "open"
        ? new HeroWalk(hero, { dress, standing: true })
        : null;
    for (const { mesh, level } of hero.meshes) {
      // The shadow pass draws the coarser levels.
      if (!level) mesh.castShadow = false;
      const { attributes, index } = mesh.geometry;
      for (const part of [...Object.values(attributes), index])
        (part.isInterleavedBufferAttribute ? part.data : part).onUpload(forget);
    }
    await painted;
    // Uploads go one to a task. Then nothing is left to stall the first frame.
    for (const path of new Set(used)) {
      const map = await maps.get(path).texture;
      map.onUpdate = dropMips;
      renderer.initTexture(map);
      await nextTask();
    }
    await prepare(hero.group);
    scene.add(hero.group);
    const relaxed = spec.characters[id].pose === "relaxed";
    return { hero, walk, runway, stance, relaxed, used, hair: 0 };
  }
  // The reflection and the shadows are drawn first, from figures one level coarser.
  function coarse(on) {
    actors.forEach(({ hero, hair }) => {
      if (!hero.group.visible) return;
      if (on) hero.show(Math.min(3, hero.level + 1));
      else hero.show(hero.level, Math.max(hair, hero.level));
    });
  }
  // `level` pins the detail for inspection. Playback leaves it to the distance.
  // `once` plays the show a single time from an empty stage, for a film.
  function update(clock, camera, lines, level, once) {
    clearSoles();
    actors.forEach((actor, i) => {
      const { hero, walk, runway, stance, relaxed } = actor;
      const t = once
        ? clock - i * beat
        : wrap(clock - i * beat + duration / 2) - duration / 2;
      const p = blocking(t);
      hero.group.visible = !!p;
      if (!p) return;
      const { at, yaw, d, weight, parade } = p;
      hero.group.position.set(at.x, -hero.floor, at.z);
      hero.group.rotation.y = yaw;
      const distance = at.distanceTo(camera.position);
      hero.setLevel(
        level ??
          hero.levelFor(
            distance,
            camera.fov,
            renderer.domElement.height * 0.65,
          ),
      );
      const tall =
        (1.7 * renderer.domElement.height * 0.65) /
        (2 * Math.tan(T.MathUtils.degToRad(camera.fov / 2)) * distance);
      actor.hair = once || tall > HAIR_PIXELS * (actor.hair ? 1 : 0.88) ? 0 : 1;
      hero.setPixel(camera.fov, lines);
      const cycle = d / (walk.period * walk.pace) + 0.03;
      // The viewer, wherever the camera is.
      hero.group.updateMatrixWorld();
      hero.attend = {
        at: hero.group.worldToLocal(eye.copy(camera.position)),
        weight: (1 - weight) * (1 - smooth(t, 2.55, 2.95)) * 0.95,
      };
      hero.update(
        once ? clock + duration : clock,
        true,
        (bones) => {
          if (stance && weight < 1) {
            stance.at(0)(bones);
            hero.step.share = 0;
          } else if (weight < 1) walk.stand(relaxed);
          if (parade < 1) walk.at(cycle)(bones);
          if (parade > 0) runway.at(cycle, weight * parade)(bones);
          // The cloth follows the whole walk. Each gait sets its own share, so the blend from one to the other left a skirt half still over moving legs.
          hero.step.share = weight;
        },
        1 - weight,
      );
      for (const side of ["Left", "Right"]) {
        const [heel, tip] = nextSole() ?? [];
        if (heel) walk.sole(side, heel, tip);
      }
    });
  }
  const onStage = (i) => actors[i].hero.group.visible;
  return { add, remove, onStage, coarse, update, actors };
}

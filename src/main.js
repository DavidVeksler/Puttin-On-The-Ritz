import "@fontsource/cinzel/latin-400.css";
import "@fontsource/josefin-sans/latin-400.css";
import "@fontsource/josefin-sans/latin-500.css";
import "./style.css";
import * as T from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { buildEnvironment } from "./environment";
import { company, cast, beat, wrap, stop } from "./show";
import { castPicker } from "./cast.js";
import { lens } from "./portrait";
import { lights } from "./lights";
import { quality } from "./quality";
import { warmer } from "./warm";
import spec from "../assets/human-characters.json";
const $ = (id) => document.getElementById(id);
const canvas = document.querySelector("canvas"),
  dialog = document.querySelector("dialog"),
  audio = document.querySelector("audio");
const fail = (message) => {
  $("status").hidden = false;
  $("status").textContent = message;
};
// The frame is drawn and antialiased in the lens target. The canvas only receives it.
const context = canvas.getContext("webgl2", {
  antialias: false,
  alpha: false,
  depth: false,
  powerPreference: "high-performance",
});
if (!context) fail("Enable WebGL 2 to see the runway.");
// A film render (docs/film.md) draws every frame on demand at the size it asks for.
const filming = import.meta.env.MODE === "film" && !!window.gpuVideo;
const handheld = matchMedia("(pointer: coarse)").matches;
// Browsers drop the context of a background tab under memory pressure. The data
// behind it was freed after upload, so start again, before Three.js draws from it.
canvas.addEventListener("webglcontextrestored", (e) => {
  e.stopImmediatePropagation();
  location.reload();
});
const renderer = new T.WebGLRenderer({ canvas, context, antialias: false });
// Reading a link log waits for the compiler. Development keeps the messages.
renderer.debug.checkShaderErrors = import.meta.env.DEV;
renderer.toneMapping = T.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = T.PCFShadowMap;
renderer.shadowMap.autoUpdate = false;
const scene = new T.Scene(),
  camera = new T.PerspectiveCamera(33, 1, 0.035, 200);
scene.background = new T.Color(0x071328);
scene.fog = new T.FogExp2(0x101932, 0.009);
const orbit = new OrbitControls(camera, canvas);
orbit.enableDamping = true;
orbit.maxPolarAngle = Math.PI * 0.499;
orbit.minDistance = 0.24;
orbit.maxDistance = 29;
// Frames are drawn while something moves, and once after `dirty` is set.
let dirty = true;
function resize() {
  dirty = true;
  // CSS sizes the canvas. A width set here would widen a phone's page after it turns.
  const { clientWidth: width, clientHeight: height } = canvas;
  camera.aspect = width / height;
  camera.fov = camera.aspect < 0.9 ? 40 : 33;
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(
    filming
      ? devicePixelRatio
      : Math.min(devicePixelRatio, 1.65, Math.sqrt(2600000 / (width * height))),
  );
  renderer.setSize(width, height, false);
}
resize();
// A window event can come before the canvas has its new size. This comes after layout.
new ResizeObserver(resize).observe(canvas);
let automatic = true;
orbit.addEventListener("start", () => {
  automatic = false;
});
function front() {
  automatic = true;
  orbit.target.set(0, 0.91, -0.57);
  camera.position.set(0.025, 1.24, 3.6);
  orbit.update();
}
front();
lights(scene);
// Uploads and compiling hold up everything else on the GPU, so the page is painted first.
const painted = new Promise((done) => {
  setTimeout(done, 1200);
  try {
    new PerformanceObserver(done).observe({ type: "paint", buffered: true });
  } catch {
    done();
  }
});
const view = lens(renderer, scene, camera, filming ? 96 : undefined),
  prepareObject = warmer(renderer, scene, camera, view.target, painted),
  water = buildEnvironment(scene, {
    skyWidth: handheld ? 2048 : undefined,
    mirror: filming ? [2304, 1536, 4] : undefined,
  }),
  actors = company(scene, renderer, {
    prepare: prepareObject,
    painted,
    // Each decoder keeps its own memory.
    workers: handheld || navigator.hardwareConcurrency < 8 ? 2 : 4,
  }),
  detail = quality({ limit: handheld ? 36 : 22 });
let clock = -1.15,
  playing = true,
  last = 0,
  selection = 0,
  portrait = false;
function follow(t) {
  const ease = T.MathUtils.smootherstep;
  const blend = ease(t, -0.76, 1.05) * (1 - ease(t, 2.35, 3.84));
  const id = cast[selection][0];
  const height = spec.characters[spec.characters[id].actor || id].height;
  const mix = (a, b) => T.MathUtils.lerp(a, b, blend);
  orbit.target.set(0, mix(0.91, height - 0.18), -0.57);
  camera.position.set(
    mix(0.025, 0),
    mix(1.24, height - 0.1),
    mix(3.6, camera.aspect < 0.8 ? 0.57 : 0.34),
  );
  return blend;
}
const ready = new Set();
function setPlaying(value) {
  playing = value;
  $("play").title = value ? "Pause (Space)" : "Play (Space)";
  $("play").setAttribute("aria-label", value ? "Pause" : "Play");
  $("play")
    .querySelector("path")
    .setAttribute(
      "d",
      value ? "M6 4h4v16H6zM14 4h4v16h-4z" : "M6 3l15 9-15 9z",
    );
  if (value && portrait) {
    portrait = false;
    front();
  }
}
function closeup() {
  setPlaying(false);
  portrait = true;
  automatic = false;
  clock = selection * beat + 0.5;
  const id = cast[selection][0],
    person = spec.characters[id];
  const h = spec.characters[person.actor || id].height;
  orbit.target.set(0, h - 0.19, -0.57);
  camera.position.set(0, h - 0.105, camera.aspect < 0.8 ? 0.49 : 0.24);
  orbit.update();
}
function select(i) {
  selection = (i + cast.length) % cast.length;
  clock = selection * beat + 1.24;
  if (portrait) closeup();
}
$("play").onclick = () => setPlaying(!playing);
$("prev").onclick = () => select(selection - 1);
$("next").onclick = () => select(selection + 1);
$("reset").onclick = () => {
  portrait = false;
  front();
};
$("portrait").onclick = closeup;
$("info").onclick = () => dialog.showModal();
$("close").onclick = () => dialog.close();
if (!document.fullscreenEnabled) $("full").hidden = true;
$("full").onclick = () =>
  document.fullscreenElement
    ? document.exitFullscreen()
    : document.documentElement.requestFullscreen();
async function startMusic() {
  try {
    await audio.play();
  } catch (e) {
    // Autoplay was blocked, or the visitor muted while the recording loaded.
    if (e.name === "NotAllowedError" || e.name === "AbortError") return;
    $("sound").title = "Recording unavailable";
    $("sound").querySelector("span").textContent = "Unavailable";
  }
}
$("sound").onclick = () => (audio.paused ? startMusic() : audio.pause());
// Sound defaults to on. It starts with the first person, so the recording does not
// compete with the models for a slow connection. The first gesture starts it sooner,
// which is also what browsers that block autoplay need.
let begun = false;
const gestures = ["pointerup", "keydown"];
const firstGesture = (e) => {
  if (!e.target.closest?.("#sound")) startMusic();
};
for (const type of gestures) window.addEventListener(type, firstGesture, true);
audio.addEventListener(
  "play",
  () => {
    begun = true;
    for (const type of gestures)
      window.removeEventListener(type, firstGesture, true);
  },
  { once: true },
);
audio.onplay = audio.onpause = () => {
  $("sound").setAttribute("aria-pressed", String(!audio.paused));
  $("sound").setAttribute(
    "aria-label",
    audio.paused ? "Play music" : "Mute music",
  );
  $("sound").querySelector("span").textContent = audio.paused
    ? "Sound off"
    : "Sound on";
};
window.addEventListener("keydown", (e) => {
  if (roster.open || dialog.open || e.altKey || e.ctrlKey || e.metaKey) return;
  const id = { ArrowRight: "next", ArrowLeft: "prev", " ": "play", r: "reset" }[
    e.key
  ];
  if (id && !(e.key === " " && e.target.closest("button"))) {
    e.preventDefault();
    $(id).click();
  }
});
const roster = castPicker(
  cast,
  () => selection,
  (i) => {
    selection = i;
    closeup();
    prepare();
  },
);
// scripts/bodies.mjs photographs each look standing at the front mark.
if (import.meta.env.DEV)
  window.fullLength = (i) => {
    setPlaying(false);
    portrait = automatic = false;
    selection = i;
    // Nobody has their eyes shut at this moment.
    clock = i * beat + 1.8;
    camera.fov = 20;
    camera.updateProjectionMatrix();
    orbit.target.set(0, 0.85, -0.57);
    camera.position.set(0, 1.1, 5.95);
    orbit.update();
    prepare();
  };
let shown = -1,
  drawnClock,
  rested = true;
function render(now) {
  const elapsed = now - last,
    delta = Math.min(elapsed / 1000, 0.1);
  last = now;
  if (roster.open) return;
  if (playing && !dialog.open && ready.has(selection))
    clock = wrap(clock + delta);
  const progress = wrap(clock + beat - stop) / beat;
  selection = Math.floor(progress);
  $("line").style.transform = "scaleX(" + (progress % 1) + ")";
  if (shown !== selection) {
    shown = selection;
    prepare();
    const [, name, outfit] = cast[selection];
    $("name").textContent = name;
    $("outfit").textContent = outfit;
    $("look").textContent =
      "Look " + String(selection + 1).padStart(2, "0") + " / " + cast.length;
  }
  $("status").hidden = ready.has(selection);
  document.body.dataset.loaded = String(ready.has(selection));
  const blend = automatic ? follow(((progress % 1) - 1) * beat + stop) : 0;
  const moved = orbit.update() || clock !== drawnClock;
  // A still picture is drawn once more at full resolution, then left alone.
  if (!moved && !dirty && rested) return;
  if (moved && !rested && ready.size) detail.frame(elapsed);
  rested = !moved;
  dirty = false;
  drawnClock = clock;
  const scale = rested ? 1 : detail.scale;
  camera.updateMatrixWorld();
  actors.update(clock, camera, renderer.domElement.height * scale);
  water.tick(clock);
  renderer.shadowMap.needsUpdate = true;
  actors.coarse(true);
  scene.updateMatrixWorld();
  water.reflect(renderer, camera);
  actors.coarse(false);
  view.draw(
    orbit.getDistance(),
    portrait ? 1 : T.MathUtils.smoothstep(blend, 0.15, 0.93),
    scale,
  );
}

// The stage opens as soon as it can be drawn, whether or not anybody is ready.
water.ready
  .then(() => prepareObject(scene))
  .catch(console.error)
  .then(() => filming || renderer.setAnimationLoop(render));

// Prioritize the selected look and both visible lanes. A paused show stops prefetching.
// Others leave once `keep` are loaded and they have walked off.
const WINDOW = [0, 1, -1, 2, -2, 3],
  keep = handheld ? WINDOW.length : 8;
const place = (offset) => (selection + offset + cast.length) % cast.length;
function makeRoom() {
  const wanted = new Set(WINDOW.map(place));
  const ahead = (i) => (i - selection + cast.length) % cast.length;
  // Whoever returns last leaves first.
  const spare = [...ready]
    .filter((i) => !wanted.has(i) && !actors.onStage(i))
    .sort((a, b) => ahead(b) - ahead(a));
  while (ready.size >= keep && spare.length) {
    const i = spare.shift();
    ready.delete(i);
    actors.remove(i);
  }
}
async function add(i) {
  for (let attempt = 1; ; attempt++)
    try {
      return await actors.add(i);
    } catch (e) {
      if (attempt === 3) throw e;
      await new Promise((done) => setTimeout(done, attempt * 1500));
    }
}
let loading = false;
async function prepare() {
  if (loading) return;
  loading = true;
  try {
    for (;;) {
      const i = WINDOW.map(place).find((n) => !ready.has(n));
      if (i === undefined) break;
      makeRoom();
      await add(i);
      ready.add(i);
      dirty = true;
      if (!document.body.dataset.ready && !begun) startMusic();
      document.body.dataset.ready = "true";
    }
  } catch (e) {
    console.error(e);
    renderer.setAnimationLoop(null);
    fail("The cast could not load. Reload to try again.");
  } finally {
    loading = false;
  }
}
if (filming) {
  const { shotAt, smoother } = await import("./film.js");
  const smooth = smoother(renderer, camera);
  let start = 0;
  window.gpuVideoHooks = {
    canvas,
    ready: water.ready
      .then(() => prepareObject(scene))
      .then(async () => {
        for (let i = 0; i < cast.length; i++) await add(i);
      }),
    load(shot) {
      start = shot.data.start;
    },
    frame(t) {
      const { clock, close, focus } = shotAt(start + t, camera);
      camera.updateMatrixWorld();
      actors.update(clock, camera, renderer.domElement.height, undefined, true);
      water.at(start + t);
      renderer.shadowMap.needsUpdate = true;
      actors.coarse(true);
      scene.updateMatrixWorld();
      water.reflect(renderer, camera);
      actors.coarse(false);
      const blur = T.MathUtils.smoothstep(close, 0.15, 0.93);
      smooth((into, turn) => view.draw(focus, blur, 1, into, turn));
    },
  };
} else prepare();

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
import spec from "../assets/human-characters.json";
const $ = (id) => document.getElementById(id);
const canvas = document.querySelector("canvas"),
  dialog = document.querySelector("dialog"),
  audio = document.querySelector("audio");
const fail = (message) => {
  $("status").hidden = false;
  $("status").textContent = message;
};
if (
  !canvas.getContext("webgl2", {
    antialias: true,
    alpha: false,
    powerPreference: "high-performance",
  })
)
  fail("Enable WebGL 2 to see the runway.");
const renderer = new T.WebGLRenderer({ canvas, antialias: true });
renderer.toneMapping = T.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = T.PCFShadowMap;
const scene = new T.Scene(),
  camera = new T.PerspectiveCamera(33, 1, 0.035, 200);
scene.background = new T.Color(0x071328);
scene.fog = new T.FogExp2(0x101932, 0.009);
const orbit = new OrbitControls(camera, canvas);
orbit.enableDamping = true;
orbit.maxPolarAngle = Math.PI * 0.499;
orbit.minDistance = 0.24;
orbit.maxDistance = 29;
function resize() {
  camera.aspect = innerWidth / innerHeight;
  camera.fov = camera.aspect < 0.9 ? 40 : 33;
  camera.updateProjectionMatrix();
  renderer.setPixelRatio(
    Math.min(
      devicePixelRatio,
      1.65,
      Math.sqrt(2600000 / (innerWidth * innerHeight)),
    ),
  );
  renderer.setSize(innerWidth, innerHeight);
}
resize();
window.addEventListener("resize", resize);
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
scene.add(new T.HemisphereLight(0xfff3ef, 0xc0caff, 0.81));
function light(color, power, x, y, z) {
  const l = new T.DirectionalLight(color, power);
  l.position.set(x, y, z);
  l.target.position.z = -5;
  scene.add(l, l.target);
  return l;
}
const key = light(0xffe5c5, 2.6, 6, 6, 2);
key.castShadow = true;
key.shadow.mapSize.set(1536, 1536);
Object.assign(key.shadow.camera, {
  left: -7,
  right: 7,
  top: 8,
  bottom: -8,
  near: 0.1,
  far: 29,
});
key.shadow.normalBias = 0.009;
key.shadow.bias = -0.00025;
light(0xb4d5ff, 2.35, -4, 4, -11);
light(0xfff3df, 0.65, -3, 2, 4);
const water = buildEnvironment(scene),
  actors = company(scene, renderer);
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
  orbit.target.set(0, mix(0.91, height - 0.2), -0.57);
  camera.position.set(
    mix(0.025, 0),
    mix(1.24, height - 0.12),
    mix(3.6, camera.aspect < 0.8 ? 0.57 : 0.34),
  );
  return blend;
}
const ready = new Set(),
  drawPortrait = lens(renderer, scene, camera);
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
// Sound defaults to on. Browsers that block autoplay start it on the first gesture.
const gestures = ["pointerup", "keydown"];
const firstGesture = (e) => {
  if (!e.target.closest?.("#sound")) startMusic();
};
for (const type of gestures) window.addEventListener(type, firstGesture, true);
audio.addEventListener(
  "play",
  () => {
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
startMusic();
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
let shown = -1;
function render(now) {
  const delta = Math.min((now - last) / 1000, 0.1);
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
  orbit.update();
  actors.update(clock, camera);
  water(clock, camera, renderer);
  if (portrait || blend > 0.15)
    drawPortrait(
      orbit.getDistance(),
      portrait ? 1 : T.MathUtils.smoothstep(blend, 0.15, 0.93),
    );
  else renderer.render(scene, camera);
}

// Prioritize the selected look and both visible lanes. A paused show stops prefetching.
let loading = false;
async function prepare() {
  if (loading) return;
  loading = true;
  try {
    for (;;) {
      const i = [0, 1, -1, 2, -2, 3]
        .map((offset) => (selection + offset + cast.length) % cast.length)
        .find((n) => !ready.has(n));
      if (i === undefined) break;
      await actors.add(i);
      ready.add(i);
      if (ready.size === 1) {
        document.body.dataset.ready = "true";
        renderer.setAnimationLoop(render);
      }
    }
  } catch (e) {
    console.error(e);
    renderer.setAnimationLoop(null);
    fail("The cast could not load. Reload to try again.");
  } finally {
    loading = false;
  }
}
prepare();

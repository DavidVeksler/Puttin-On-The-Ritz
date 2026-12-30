/** Today's characters and the new ones on one stage, under one light, through one tone curve. Driven by tools/shoot.mjs through `window.bench.show`. */
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/examples/jsm/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { SMAAPass } from 'three/examples/jsm/postprocessing/SMAAPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { bodyOf, HeroHuman, loadHuman, type HumanId } from '../baseline/src/humans/hero';
import SPEC from '../baseline/assets/human-characters.json';
import type { AssetLibrary } from '../baseline/src/assets';
import { headPlace, placed, turned, type HeadPlace } from './place';
import { renew } from './person';
import { seen } from './seen';
import { bakeOpen } from './open-sky';

const renderer = new THREE.WebGLRenderer({ antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
document.body.append(renderer.domElement); renderer.setSize(innerWidth, innerHeight);
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(20, innerWidth / innerHeight, 0.02, 50);
const composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(innerWidth, innerHeight, { type: THREE.HalfFloatType }));
composer.addPass(new RenderPass(scene, camera)); composer.addPass(new OutputPass()); composer.addPass(new SMAAPass());
const ktx = new KTX2Loader().setTranscoderPath('/node_modules/three/examples/jsm/libs/basis/').detectSupport(renderer), gltf = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
export const texture = (url: string): Promise<THREE.Texture> => ktx.loadAsync(url);
const today: AssetLibrary = {
  model: name => gltf.loadAsync(`/baseline/public/models/${name}.glb`) as never,
  texture: path => ktx.loadAsync(`/baseline/public/${path}`)
};
const json = async (url: string) => (await fetch(url)).json();

interface Solved { width: number; K: number[][]; R: number[][]; t: number[] }
const cameraAt = (c: Solved): number[] => [0, 1, 2].map(i => -(c.R[0][i] * c.t[0] + c.R[1][i] * c.t[1] + c.R[2][i] * c.t[2]));
interface Person { human: HeroHuman; place: HeadPlace; origin: number[] }
const people = new Map<string, Promise<Person>>();
/** Where the front picture was taken from; without pictures, from where such a picture is taken. */
async function viewpoint(id: string, origin: number[]): Promise<number[]> { const r = await fetch(`/inputs/people/${id}/cameras.json`); return r.ok && r.headers.get('content-type')?.includes('json') ? cameraAt((await r.json()).front) : [origin[0], origin[1] - 1.4, origin[2]]; }
/** The head of a figure without pictures, from its own model: points about the eyes in metres (x to the person's left, y back, z up), and how far today's lids stand open. For tools/from_model.py. */
async function head(id: HumanId): Promise<unknown> {
  const human = new HeroHuman(id, await loadHuman(today, id)); human.update(0, false);
  const near = headPlace(human, [[0.03, 0, 0], [-0.03, 0, 0]]), half = near.eyes[0].distanceTo(near.eyes[1]) / 2, eyes = [[half, 0, 0], [-half, 0, 0]], place = headPlace(human, eyes), g = human.meshes.find(m => m.part === 'skin' && m.level === 0)!.mesh.geometry, p = g.attributes.position, back = place.turn.clone().invert(), v = new THREE.Vector3(), points: number[] = [], at: number[] = [], uv = g.attributes.uv;
  for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i).sub(place.middle).applyMatrix3(back); if (v.y > -0.13 && v.length() < 0.26) { points.push(v.x, -v.z, v.y); at.push(uv.getX(i), uv.getY(i)); } }
  scene.add(human.group); const open = seen(renderer, human, place, placed(place, [0, -1.4, 0], [0, 0, 0]))().open; scene.remove(human.group);
  return { eyes, points, at, open };
}
function person(id: HumanId, look: string): Promise<Person> {
  const key = `${id}|${look}`;
  if (!people.has(key)) people.set(key, (async () => {
    const human = new HeroHuman(id, await loadHuman(today, id)), own = bodyOf(id), source = await json(`/out/${own}/eyes.json`) as { eyes: number[][] };
    human.update(0, false);
    const place = headPlace(human, source.eyes), origin = [0, 1, 2].map(k => (source.eyes[0][k] + source.eyes[1][k]) / 2);
    if (look !== 'today') await renew(human, place, look, { texture, json, renderer, look: seen(renderer, human, place, placed(place, await viewpoint(own, origin), origin)) });
    scene.add(human.group); human.group.visible = false;
    return { human, place, origin };
  })());
  return people.get(key)!;
}

/** Suns (direction on the figure, linear colour) and a sky of the same light for what mirrors it. */
interface Light { suns: { d: THREE.Vector3; c: THREE.Color; soft?: number }[]; sky: THREE.Color; ground: THREE.Color; fill: number; mirror: number }
const probes: THREE.Texture[] = [];
function sky(light: Light): THREE.Texture {
  const s = new THREE.Scene(), suns = light.suns.slice(0, 24);
  s.add(new THREE.Mesh(new THREE.SphereGeometry(10, 64, 48), new THREE.ShaderMaterial({ side: THREE.BackSide,
    uniforms: { d: { value: Array.from({ length: 24 }, (_, i) => suns[i]?.d ?? new THREE.Vector3(0, 1, 0)) }, c: { value: Array.from({ length: 24 }, (_, i) => suns[i] ? new THREE.Vector3(suns[i].c.r, suns[i].c.g, suns[i].c.b) : new THREE.Vector3()) }, k: { value: Array.from({ length: 24 }, (_, i) => suns[i]?.soft ?? 40) }, up: { value: light.sky }, down: { value: light.ground } },
    vertexShader: 'varying vec3 p; void main(){ p = position; gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 ); }',
    fragmentShader: 'varying vec3 p; uniform vec3 d[24], c[24], up, down; uniform float k[24]; void main(){ vec3 v = normalize( p ), o = mix( down, up, smoothstep( -0.15, 0.15, v.y ) ); for ( int i = 0; i < 24; i ++ ) o += c[i] * k[i] * 0.16 * exp( k[i] * ( dot( v, d[i] ) - 1.0 ) ); gl_FragColor = vec4( o, 1.0 ); }' })));
  const g = new THREE.PMREMGenerator(renderer), t = g.fromScene(s, 0.01).texture; g.dispose(); probes.push(t); return t;
}
const sunAt = (elevation: number, azimuth: number): THREE.Vector3 => { const e = elevation * Math.PI / 180, a = azimuth * Math.PI / 180; return new THREE.Vector3(Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)); };
const C = (hex: number, k = 1): THREE.Color => new THREE.Color(hex).multiplyScalar(k);
/** Fixed test lights; azimuth from the figure's front to its left. The first three are Concordia's own bench lights. */
const LIGHTS: Record<string, () => Light> = {
  beach: () => ({ suns: [{ d: sunAt(52, 35), c: C(0xfff1dd, 3.1) }], sky: C(0xbfd4ea, 0.95), ground: C(0xb59c78, 0.6), fill: 0.52, mirror: 0.5 }),
  side: () => ({ suns: [{ d: sunAt(25, 95), c: C(0xfff3e6, 3.4) }], sky: C(0x8090a5, 0.4), ground: C(0x6b6258, 0.25), fill: 0.22, mirror: 0.5 }),
  evening: () => ({ suns: [{ d: sunAt(14, 60), c: C(0xffb877, 2.4) }], sky: C(0x8d9cc0, 0.55), ground: C(0x80685a, 0.35), fill: 0.3, mirror: 0.5 }),
  studio: () => ({ suns: [{ d: sunAt(38, -48), c: C(0xfff4ea, 2.0), soft: 14 }, { d: sunAt(20, 50), c: C(0xeaf0ff, 0.35), soft: 8 }], sky: C(0xe9e2da, 0.55), ground: C(0xb9aca0, 0.4), fill: 0.42, mirror: 0.8 })
};
const lamps: THREE.DirectionalLight[] = [], hemisphere = new THREE.HemisphereLight(); scene.add(hemisphere);

interface Request { id: HumanId; look?: string; light?: string; view?: 'front' | 'three_quarter_left' | 'three_quarter_right'; yaw?: number; pitch?: number; distance?: number; fov?: number; drop?: number; hide?: string[]; exposure?: number; t?: number; level?: 0 | 1 | 2 | 3; flat?: boolean; background?: number }
async function show(q: Request): Promise<Record<string, unknown>> {
  const { human, place, origin } = await person(q.id, q.look ?? 'today');
  for (const p of people.values()) (await p).human.group.visible = false;
  human.group.visible = true; human.setLevel(q.level ?? 0); human.update(q.t ?? 0, q.t !== undefined);
  for (const m of human.meshes) if (q.hide?.includes(m.part)) m.mesh.visible = false;
  let light: Light;
  if (q.light === 'picture') {
    const l = await json(`/out/${q.id}/light.json`) as { dirs: number[][]; weights: number[]; colour: number[] }, white = new THREE.Color().fromArray(l.colour);
    // The strongest two dozen, with the rest given to the nearest of them.
    const order = l.weights.map((w, i) => ({ w, i })).sort((a, b) => b.w - a.w), top = order.slice(0, 24).map(o => ({ d: l.dirs[o.i], w: o.w }));
    for (const o of order.slice(24)) if (o.w > 0) { let best = 0, dot = -2; top.forEach((t, k) => { const x = t.d.reduce((s, v, j) => s + v * l.dirs[o.i][j], 0); if (x > dot) { dot = x; best = k; } }); top[best].w += o.w; }
    light = { suns: top.map(t => ({ d: turned(place, t.d), c: white.clone().multiplyScalar(t.w * Math.PI) })), sky: C(0), ground: C(0), fill: 0, mirror: 1 };
  } else light = LIGHTS[q.light ?? 'beach']();
  while (lamps.length < light.suns.length) { const l = new THREE.DirectionalLight(); lamps.push(l); scene.add(l, l.target); }
  lamps.forEach((l, i) => { const s = light.suns[i]; l.visible = !!s; if (s) { l.position.copy(s.d); l.color.copy(s.c); l.intensity = 1; } });
  hemisphere.color.copy(light.sky); hemisphere.groundColor.copy(light.ground); hemisphere.intensity = light.fill > 0 ? light.fill / 0.95 : 0;
  while (probes.length) probes.pop()!.dispose();
  const probe = sky(light); scene.environment = probe; scene.environmentIntensity = light.mirror; human.setEnvironment(probe);
  scene.background = new THREE.Color(q.background ?? 0xb9b4ad);
  renderer.toneMapping = q.flat ? THREE.NoToneMapping : THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = q.exposure ?? 0.8;
  if (q.view) {
    const c = (await json(`/inputs/people/${q.id}/cameras.json`))[q.view] as Solved, eye = cameraAt(c);
    camera.position.copy(placed(place, eye, origin)); camera.fov = 2 * Math.atan(c.width / 2 / c.K[1][1]) * 180 / Math.PI;
    camera.up.copy(turned(place, c.R[1].map(x => -x))); camera.lookAt(camera.position.clone().add(turned(place, c.R[2])));
  } else {
    const yaw = (q.yaw ?? 0) * Math.PI / 180, pitch = (q.pitch ?? 0) * Math.PI / 180, d = q.distance ?? 1.1, target = placed(place, [origin[0], origin[1] + 0.03, origin[2] - (q.drop ?? 0.025)], origin);
    camera.position.copy(turned(place, [Math.sin(yaw) * Math.cos(pitch), -Math.cos(yaw) * Math.cos(pitch), Math.sin(pitch)]).multiplyScalar(d).add(target)); camera.up.set(0, 1, 0); camera.fov = q.fov ?? 18; camera.lookAt(target);
  }
  camera.updateProjectionMatrix(); human.setPixel(camera.fov, renderer.domElement.height);
  renderer.info.autoReset = false;
  for (let i = 0; i < 3; i++) { renderer.info.reset(); composer.render(); await new Promise(requestAnimationFrame); }
  return { triangles: renderer.info.render.triangles, scale: place.scale, lids: human.group.userData.lids };
}
/** Everything the finish changed on a figure, in its own metres: read by tools/ship.mjs. */
async function parts(id: HumanId, look: string): Promise<unknown> {
  const { human } = await person(id, look), pack = (a: THREE.BufferAttribute | THREE.InterleavedBufferAttribute | null): unknown => {
    if (!a) return null;
    const f = new Float32Array(a.count * a.itemSize); for (let i = 0; i < a.count; i++) for (let k = 0; k < a.itemSize; k++) f[i * a.itemSize + k] = a.getComponent(i, k);
    const bytes = new Uint8Array(f.buffer); let s = ''; for (let i = 0; i < bytes.length; i += 32768) s += String.fromCharCode(...bytes.subarray(i, i + 32768)); return { size: a.itemSize, data: btoa(s) };
  };
  const u = human.materials.hair.userData.uniforms as Record<string, { value: unknown }>;
  return { lids: human.group.userData.lidLines, hair: human.group.userData.hairLook, uniforms: Object.keys(u ?? {}), brow: `#${human.materials.fibres.color.getHexString()}`, lash: `#${(human.materials.fibres.userData.uniforms as { uLash: { value: THREE.Color } }).uLash.value.getHexString()}`,
    meshes: human.meshes.filter(m => ['skin', 'hair', 'fibres'].includes(m.part)).map(({ part, level, mesh }) => ({ name: `${part}_lod${level}`, part, level, index: part === 'skin' ? null : pack(mesh.geometry.index), shapes: part === 'fibres' && mesh.geometry.morphAttributes.position ? Object.entries(mesh.morphTargetDictionary!).sort((a, b) => a[1] - b[1]).map(([name, k]) => [name, pack(mesh.geometry.morphAttributes.position![k] as THREE.BufferAttribute)]) : null,
      attributes: Object.fromEntries(Object.entries(mesh.geometry.attributes).filter(([n]) => part !== 'skin' || ['position', 'bake', 'uv1'].includes(n)).map(([n, a]) => [n, pack(a as THREE.BufferAttribute)])) })) };
}
Object.assign(window, { bench: { /** People who are not in the cast list: the crowd's (tools/ship.mjs --extra). */ add: (entries: object) => { Object.assign(SPEC.characters, entries); }, head, parts, show, people, bakeOpen, renderer } });

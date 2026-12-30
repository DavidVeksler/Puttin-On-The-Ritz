/**
 * One hero human in the scene (docs/specs/human-characters-spec.md): the skinned parts of public/models/humans/<id>.glb, their materials, four levels of detail and the
 * small movements of somebody at rest. The model's pose is the skeleton's rest pose, with joints already corrected, so the bones only add a few degrees.
 *
 * The group is in metres, y up, facing +z. The skeleton is kept outside the scene graph: bone matrices stay in the figure's own space, where single precision is a
 * hundredth of a millimetre, and only the group's matrix carries it to its place on the ring.
 */
import * as THREE from 'three';
import type { AssetLibrary } from '../assets';
import SPEC from '../../assets/human-characters.json';
import TEXTURE_VERSIONS from '../../assets/human-texture-versions.json';
import { nextTask } from '../kit-geometry';
import { valuesOf } from './attributes';
import { dropCoveredSkin } from './covered-skin';
import { clothMaterial, croppedHairMaterial, eyeMaterial, fibreMaterial, FULL_SKIN, setLids, skinMaterial, tearMaterial, type ClothLook, type EyeLook, type Finish, type LidLines, type SharedMaps, type SkinMaps, type SkinMode } from './materials';
import { hairCardMaterial, type HairLook } from './hair';
import { idleOf, type IdleState } from './idle';
import { Flex, flexes } from './flex';
import { wearsWhistle, Whistle } from './whistle';

export type HumanId = keyof typeof SPEC.characters;
export const HUMAN_IDS = Object.keys(SPEC.characters) as HumanId[];
/** Shared parts a person is finished with (docs/specs/person-finish-spec.md): whose body skin, multiplied by `tint`; the strand sheet of the cut, and how unevenly its strands end. */
interface PersonFinish { body: string; tint: number[]; sheet: string; ends: number }
type Entry = { actor?: string; /** The smile for somebody they look at, 0 to 1.5. */ greets?: number; look: Partial<Look>; seat?: unknown; finish?: PersonFinish };
const finishOf = (id: HumanId): PersonFinish | undefined => (SPEC.characters[id] as Entry).finish;
/** Whose body, face, skin maps and hair a person wears: an entry with `actor` is that person in other clothes and another pose. */
export function bodyOf(id: HumanId): HumanId { return ((SPEC.characters[id] as Entry).actor ?? id) as HumanId; }
/** The person's look, with what an `actor` entry does not change taken from the actor. */
export function lookOf(id: HumanId): Look {
  const own = SPEC.characters[id] as Entry, actor = SPEC.characters[bodyOf(id)] as Entry;
  return { ...actor.look, ...own.look } as Look;
}
type PartName = 'shade' | 'skin' | 'cloth' | 'eyes' | 'fibres' | 'tears' | 'hair';
export type Level = 0 | 1 | 2 | 3;
/** A figure's height on the screen, in pixels, from which each level is drawn. A 1.7 m figure fills 900 pixels of height at 1.1 m under the sim's 62 degree lens at 687 lines. */
export const LEVEL_PIXELS = [200, 80, 30] as const;

interface Look { /** How far the lids hang at rest, 0 wide open. */ lids: number; /** Colours of her strand hair (strands.ts). */ strands?: object; cloth: ClothLook; eyes: EyeLook; brow: string; lash?: string; hair: HairLook | { color: string } }

export interface HumanAssets { scene: THREE.Object3D; maps: SkinMaps; shared: SharedMaps; /** The figure's own geometry by source mesh, made ahead in short tasks. */ posed?: Map<THREE.SkinnedMesh, THREE.BufferGeometry> }
const VERSIONS: Record<string, string | undefined> = TEXTURE_VERSIONS;

const load = (assets: AssetLibrary, name: string, repeat = false): Promise<THREE.Texture> => assets.texture(`textures/humans/${name}.ktx2`, VERSIONS[name]).then(map => {
  if (repeat) map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.anisotropy = 8;
  return map;
});
/** The print of a person's clothes, if they wear one. */
export function printOf(assets: AssetLibrary, id: HumanId): Promise<THREE.Texture | undefined> {
  const pattern = lookOf(id).cloth.print;
  return pattern ? load(assets, `print-${pattern}`, true) : Promise.resolve(undefined);
}

/** The skin maps a person's figure is drawn with: colour, relief and mask of the body, then the face's own two. */
export function skinMapsOf(id: HumanId): string[] {
  const body = finishOf(id)?.body ?? bodyOf(id);
  return [`${body}-color`, `${body}-normal`, `${body}-mask`, ...(finishOf(id) ? [`${bodyOf(id)}-face`, `${bodyOf(id)}-face-detail`] : [])];
}

export async function loadHuman(assets: AssetLibrary, id: HumanId): Promise<HumanAssets> {
  const texture = (name: string, repeat = false) => load(assets, name, repeat), own = finishOf(id), maps = skinMapsOf(id), { hair } = lookOf(id);
  const [gltf, color, normal, mask, face, detail, micro, eye, strands, weave, folds, print] = await Promise.all([assets.model(`humans/${id}`), texture(maps[0]), texture(maps[1]), texture(maps[2]), own && texture(maps[3]), own && texture(maps[4]),
    texture('skin-micro', true), texture('eye'), texture(own?.sheet ?? 'strands', !!own), texture('weave', true), texture('folds', true), printOf(assets, id)]);
  const skins: THREE.SkinnedMesh[] = [];
  gltf.scene.traverse(object => { const mesh = object as THREE.SkinnedMesh; if (mesh.isSkinnedMesh && (/^skin_lod/.test(mesh.name) || /^skin_lod/.test(mesh.geometry.name))) skins.push(mesh); });
  skins.sort((a, b) => b.geometry.attributes.position.count - a.geometry.attributes.position.count);
  gltf.scene.updateMatrixWorld(true);
  for (const skin of skins) { await nextTask(); dropCoveredSkin(skin, skins[0]); }
  const posedBy = new Map<THREE.SkinnedMesh, THREE.BufferGeometry>(), all: THREE.SkinnedMesh[] = [];
  gltf.scene.traverse(node => { if (node instanceof THREE.SkinnedMesh) all.push(node); });
  for (const mesh of all) { await nextTask(); posedBy.set(mesh, posed(mesh, all[0].skeleton)); }
  return { posed: posedBy, scene: gltf.scene, maps: { color, normal, mask, own: own && { face: face!, detail: detail!, tint: own.tint, roots: 'tip' in hair ? hair.root : hair.color } }, shared: { micro, eye, strands, weave, folds, print } };
}

/** How far the `blink` shape goes when the eyes are shut: at 1 a sliver of the eye still shows. */
const SHUT = 1.15;
const LOOSE: Record<string, number> = { long: 1, flowing: 1, curly: 0.7, bob: 0.5, lob: 0.7, ponytail: 1 };
const looseOf = (id: HumanId): number => { const cut = (SPEC.characters as Record<string, { hair?: string }>)[bodyOf(id)]?.hair ?? ''; return cut === 'spread' ? 0.3 : LOOSE[cut] ?? 0.12; };
const Z_UP = new THREE.Matrix4().makeBasis(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, -1), new THREE.Vector3(0, 1, 0));

/** A face that a scene directs, over what the idle does. */
export interface HeroFace {
  /** Weights of the shapes of scripts/assets/humans/face-shapes.mjs. */ shapes: Record<string, number>;
  /** Lids, 0 to 1, and how far they and the gaze are the scene's rather than the idle's. */ blink: number; own: number;
  /** How far the eyes are on `at`, a point in the figure's metres, and their small shifts about it in radians. */ eyes: number; at?: THREE.Vector3; drift: [number, number];
}

export class HeroHuman {
  /** Set by a scene before `update`. */
  face: HeroFace | undefined;
  readonly group = new THREE.Group();
  private readonly idle: ReturnType<typeof idleOf>;
  readonly bones = new Map<string, THREE.Bone>();
  readonly meshes: { part: PartName; level: Level; mesh: THREE.SkinnedMesh }[] = [];
  readonly materials: Record<Exclude<PartName, 'shade'>, THREE.MeshStandardMaterial> & { shade: THREE.MeshBasicMaterial };
  /** The same materials for the levels without shapes. One material drawn by both kinds of mesh would look its program up again at every change. */
  private readonly plain = new Map<THREE.Material, THREE.Material>();
  /** What the body takes from the sky on the sand or the sling under it, baked (scripts/assets/blender/human_build.py `ground_shade`). */
  shade: THREE.Mesh | undefined;
  level: Level = 0;
  /** Set by a walk's drive (src/humans/walk.ts): where in the cycle the clothes are, in turns, and how much of a walk it is. */
  readonly step = { cycle: 0, share: 0 };
  /** The same for a run (src/lifeguard/motion.ts), which moves no clothes: her whistle swings by it. */
  readonly stride = { cycle: 0, share: 0 };
  /** The clock of the last pose, seconds. */
  now = 0;
  /** On a cord round her neck. */
  readonly whistle: Whistle | undefined;
  /** How freely the hair hangs: 1 down to the shoulders, near 0 cut short. */
  private readonly loose: number;
  readonly floor: number;
  private readonly lids: number;
  /** Where the lids' edges lie on the eyes, for somebody finished with the shared eye kit. */
  private readonly lidLines: LidLines | undefined;
  private readonly root = new THREE.Object3D();
  private readonly skeleton: THREE.Skeleton;
  /** Per bone: the local rotation at rest, and the rotation that takes the figure's axes into the bone's. */
  private readonly rest = new Map<string, { local: THREE.Quaternion; toBone: THREE.Quaternion; position: THREE.Vector3 }>();
  /** Per bone, its orientation in the figure's space at the skeleton's rest pose (before the authored pose), where the model ships it. */
  readonly restFrames = new Map<string, THREE.Quaternion>();
  private readonly flex: Flex | undefined;
  private readonly headTurn = new THREE.Matrix3();
  private readonly headRest = new THREE.Quaternion();
  private lastTime = NaN;
  /** Shapes a scene has moved: they go back once it lets go. */
  private faced: string[] | undefined;
  private readonly phase: number;
  private readonly twin: HeroHuman | undefined;

  constructor(readonly id: HumanId, assets: HumanAssets, options: { mode?: SkinMode; finish?: Finish; /** The same person elsewhere: geometry is shared with it. */ twin?: HeroHuman; /** Moves this one's idle in time, seconds. */ phase?: number } = {}) {
    this.idle = idleOf(id);
    this.loose = looseOf(id);
    this.phase = options.phase ?? 0;
    this.twin = options.twin;
    const look = lookOf(id), finish = options.finish;
    this.group.name = `Human / ${id}`;
    let extras: Record<string, unknown> = {};
    assets.scene.traverse(node => { if (node.userData.headTurn) extras = node.userData; });
    const own = finishOf(id);
    this.lidLines = extras.lids as LidLines | undefined;
    if (!own !== !this.lidLines) throw new Error(`${id}: the model and its entry in human-characters.json are of different finishes`);
    this.lids = this.lidLines?.rest ?? look.lids;
    this.materials = {
      shade: shadeMaterial(),
      skin: skinMaterial(assets.maps, assets.shared, options.mode ?? FULL_SKIN, finish),
      cloth: clothMaterial(look.cloth, assets.shared, finish),
      eyes: eyeMaterial(look.eyes, assets.shared, finish, this.lidLines),
      fibres: fibreMaterial(look.brow, finish, look.lash === undefined ? undefined : new THREE.Color(look.lash)),
      tears: tearMaterial(finish),
      hair: 'tip' in look.hair ? hairCardMaterial({ ...look.hair, short: own?.ends ?? (looseOf(id) < 0.3 ? 1 : 0) }, assets.shared, finish) : croppedHairMaterial(look.hair.color, finish)
    };
    if (look.strands) (this.materials.skin!.userData.uniforms.uCovered as { value: number }).value = 1;
    const bones: THREE.Bone[] = [];
    let inverses: THREE.Matrix4[] = [];
    const copies = new Map<THREE.Object3D, THREE.Object3D>();
    assets.scene.updateMatrixWorld(true);
    const source: THREE.SkinnedMesh[] = [];
    assets.scene.traverse(node => { if (node instanceof THREE.SkinnedMesh) source.push(node); });
    const skeleton = source[0].skeleton;
    for (const bone of skeleton.bones) {
      const copy = new THREE.Bone();
      copy.name = bone.name.replace(/^mixamorig:?/, '');
      copies.set(bone, copy);
      bones.push(copy);
      this.bones.set(copy.name, copy);
    }
    for (const bone of skeleton.bones) {
      const copy = copies.get(bone)!, parent = copies.get(bone.parent!);
      if (parent) { parent.add(copy); copy.position.copy(bone.position); copy.quaternion.copy(bone.quaternion); copy.scale.copy(bone.scale); }
      else { this.root.add(copy); bone.matrixWorld.decompose(copy.position, copy.quaternion, copy.scale); }
    }
    this.root.updateMatrixWorld(true);
    // The model ships in its pose: the inverse binds follow from the bones as they stand.
    inverses = bones.map(bone => bone.matrixWorld.clone().invert());
    this.skeleton = new THREE.Skeleton(bones, inverses);
    for (const bone of bones) {
      const world = bone.getWorldQuaternion(new THREE.Quaternion());
      this.rest.set(bone.name, { local: bone.quaternion.clone(), toBone: world, position: bone.position.clone() });
    }
    // The rest pose back from the shipped one: per bone the turn the build gave it (`poseTurns`, glTF axes), so another rig can drive this skeleton.
    const turns = extras.poseTurns as Record<string, number[]> | undefined;
    if (turns) for (const bone of bones) {
      const m = turns[bone.name] ?? turns[`mixamorig:${bone.name}`];
      if (!m) continue;
      const turn = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().set(m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0, 0, 0, 0, 1));
      this.restFrames.set(bone.name, turn.invert().multiply(this.rest.get(bone.name)!.toBone));
    }
    this.floor = Number(extras.floor ?? 0);
    const t = (extras.headTurn as number[] | undefined) ?? [1, 0, 0, 0, 1, 0, 0, 0, 1];
    const turn = new THREE.Matrix4().set(t[0], t[1], t[2], 0, t[3], t[4], t[5], 0, t[6], t[7], t[8], 0, 0, 0, 0, 1);
    this.headTurn.setFromMatrix4(Z_UP.clone().multiply(turn).multiply(Z_UP.clone().invert()));
    this.headRest.setFromRotationMatrix(new THREE.Matrix4().setFromMatrix3(this.headTurn));
    for (const mesh of source) {
      const match = /^(skin|cloth|eyes|fibres|tears|hair)_lod(\d)/.exec(mesh.name) ?? /^(skin|cloth|eyes|fibres|tears|hair)_lod(\d)/.exec(mesh.geometry.name);
      if (!match) continue;
      const part = match[1] as PartName, level = Number(match[2]) as Level;
      const twin = options.twin?.meshes.find(m => m.part === part && m.level === level);
      const geometry = twin?.mesh.geometry ?? assets.posed?.get(mesh) ?? posed(mesh, skeleton);
      const copy = new THREE.SkinnedMesh(geometry, level && !geometry.morphAttributes.position ? this.plainOf(this.materials[part]) : this.materials[part]);
      copy.name = `${id} ${part} ${level}`;
      copy.bindMode = 'detached';
      copy.bind(this.skeleton, new THREE.Matrix4());
      if (geometry.morphAttributes.position) { copy.morphTargetInfluences = geometry.morphAttributes.position.map(() => 0); copy.morphTargetDictionary = geometry.userData.shapes; }
      copy.frustumCulled = true;
      geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0.75, 0), 1.45);
      copy.boundingSphere = geometry.boundingSphere;
      copy.castShadow = part !== 'tears' && part !== 'fibres';
      copy.receiveShadow = true;
      copy.renderOrder = part === 'tears' ? 2 : part === 'fibres' ? 3 : part === 'hair' ? 1 : 0;
      this.meshes.push({ part, level, mesh: copy });
      this.group.add(copy);
    }
    const ball = this.meshes.find(m => m.part === 'eyes' && m.level === 0)?.mesh.geometry;
    if (ball) {
      // Half of the uv belongs to each eye.
      const middles = [new THREE.Vector4(), new THREE.Vector4()], { position, uv } = ball.attributes;
      for (let i = 0; i < position.count; i++) { const m = middles[uv.getX(i) < 0.5 ? 0 : 1]; m.x += position.getX(i); m.y += position.getY(i); m.z += position.getZ(i); m.w++; }
      const [left, right] = middles.map(m => new THREE.Vector3(m.x, m.y, m.z).divideScalar(m.w));
      this.eyes.half = left.distanceTo(right) / 2;
      this.eyes.at.lerpVectors(left, right, 0.5).sub(V2.setFromMatrixPosition(this.bones.get('Head')!.matrixWorld));
    }
    assets.scene.traverse(node => {
      if (!(node instanceof THREE.Mesh) || node instanceof THREE.SkinnedMesh || !/^shade/.test(node.name)) return;
      const geometry = options.twin?.shade?.geometry ?? flat(node);
      this.shade = new THREE.Mesh(geometry, this.materials.shade);
      this.shade.name = `${id} contact shade`;
      this.shade.renderOrder = -1;
      // The sand's triangles lie a centimetre above or below the height the figure stands on.
      if (!('seat' in SPEC.characters[id])) this.shade.position.y = 0.014;
      this.group.add(this.shade);
    });
    if (this.meshes.some(m => flexes(m.mesh.morphTargetDictionary))) this.flex = new Flex(this.bones);
    if (wearsWhistle(id)) this.whistle = new Whistle(this, finish);
    this.setLevel(0);
  }

  setShadows(cast: boolean): void {
    for (const m of this.meshes) m.mesh.castShadow = cast && m.part !== 'tears' && m.part !== 'fibres';
    this.whistle?.setShadows(cast);
  }

  setLevel(level: Level): void {
    this.level = level;
    this.show(level);
  }

  /** Draws another level for one pass, without changing what the figure's level is. Hair may be coarser than the rest: its cards are most of the triangles. */
  show(level: Level, hair: Level = level): void {
    for (const m of this.meshes) m.mesh.visible = m.level === (m.part === 'hair' ? hair : level);
    if (this.shade) this.shade.visible = level < 3;
    if (this.whistle) this.whistle.group.visible = level < 3;
  }

  /** Level for a camera: how tall the figure stands on the screen. 12 % of hysteresis keeps it from flickering at a limit. */
  levelFor(distanceM: number, fovDeg: number, lines: number): Level {
    const pixels = 1.7 * lines / (2 * Math.tan(THREE.MathUtils.degToRad(fovDeg) / 2) * Math.max(distanceM, 0.2));
    for (let i = 0; i < LEVEL_PIXELS.length; i++) if (pixels > LEVEL_PIXELS[i] * (this.level <= i ? 0.88 : 1.0)) return i as Level;
    return 3;
  }

  private plainOf(material: THREE.Material): THREE.Material {
    let plain = this.plain.get(material);
    if (!plain) {
      // `copy` would clone the uniforms in userData, and both have to read the same ones.
      const { userData } = material;
      material.userData = {};
      plain = material.clone();
      material.userData = plain.userData = userData;
      plain.onBeforeCompile = material.onBeforeCompile;
      plain.customProgramCacheKey = material.customProgramCacheKey;
      this.plain.set(material, plain);
    }
    return plain;
  }

  get triangles(): number {
    return this.meshes.reduce((sum, m) => sum + (m.mesh.visible ? m.mesh.geometry.index!.count / 3 : 0), 0);
  }

  /** The pixel size the lash shader needs: 2 tan(fov / 2) over the lines of the drawing buffer. */
  setPixel(fovDeg: number, lines: number): void {
    for (const material of [this.materials.fibres, this.materials.tears]) (material.userData.uniforms as { uPixel: { value: number } }).uPixel.value = 2 * Math.tan(THREE.MathUtils.degToRad(fovDeg) / 2) / lines;
  }

  /** The model ships seated or lying: a thigh far from upright. Its skin and clothes are only right near that pose. */
  get folded(): boolean {
    return ['Left', 'Right'].some(side => { const hip = this.bones.get(`${side}UpLeg`)!, knee = this.rest.get(`${side}Leg`)!; return V1.copy(knee.position).normalize().applyQuaternion(this.rest.get(hip.name)!.toBone).y > -0.8; });
  }

  /** The bone's local rotation and position in the shipped pose. */
  bind(name: string): { local: THREE.Quaternion; position: THREE.Vector3; world: THREE.Quaternion } | undefined {
    const r = this.rest.get(name);
    return r && { local: r.local, position: r.position, world: r.toBone };
  }

  /** Somebody to look at: where, in the figure's metres, and how much of its attention (0 to 1) that gets. */
  attend: { at: THREE.Vector3; weight: number } | undefined;
  private get greets(): number { return (SPEC.characters[this.id] as Entry).greets ?? (SPEC.characters[bodyOf(this.id)] as Entry).greets ?? 0.75; }
  /** The middle between the eyes from the head's joint, in the figure's axes at rest, and half the way from one to the other. */
  private readonly eyes = { at: new THREE.Vector3(0, 0.07, 0.08), half: 0.032 };

  /**
   * Pose for the instant `seconds` of the simulation clock: a pure function of time. `idle` false is the authored pose. `drive`, when given, poses the bones itself
   * (src/humans/hero-rig.ts) after they are reset to the shipped pose; the idle then adds only breath, blink and gaze,
   * and the share `standing` of its small turns (somebody who comes to a stop).
   */
  update(seconds: number, idle = true, drive?: (bones: Map<string, THREE.Bone>) => void, standing = 0): void {
    seconds += this.phase;
    const key = idle ? seconds : -1;
    if (!drive && !this.attend && key === this.lastTime) return;
    this.lastTime = key;
    for (const [name, bone] of this.bones) { const r = this.rest.get(name)!; bone.quaternion.copy(r.local); bone.position.copy(r.position); }
    const state: IdleState = { turns: [], lift: new THREE.Vector3(), blink: 0, breath: 0.4, gaze: [0, 0], pupil: 0.34 };
    if (idle) this.idle(seconds, state);
    else Object.assign(state, { gaze: IDLE_GAZE(this.id) });
    this.step.share = this.stride.share = 0;
    this.now = seconds;
    const sway = this.materials.hair?.userData.uniforms?.uSway?.value as THREE.Vector3 | undefined;
    if (drive) { drive(this.bones); state.lift.multiplyScalar(standing); }
    const still = drive ? standing : 1;
    // Somebody who walks looks about as well, a little less.
    const about = Math.max(still, 0.7 * this.step.share);
    if (sway) {
      const { cycle, share } = this.step, a = 2 * Math.PI * cycle, loose = this.loose, idleAir = 0.0015 * Math.sin(seconds * 1.7) + 0.001 * Math.sin(seconds * 2.9 + 1);
      sway.set(loose * (0.011 * share * Math.sin(a - 1) + idleAir), loose * 0.004 * share * Math.sin(2 * a), loose * share * (0.005 + 0.005 * Math.sin(2 * a - 1.2)));
    }
    let weight = this.attend?.weight ?? 0, yaw = 0, up = 0;
    if (weight > 0) {
      this.root.updateMatrixWorld(true);
      const to = this.eyesAt(V1).negate().add(this.attend!.at);
      yaw = Math.atan2(to.x, to.z);
      up = Math.atan2(to.y, Math.hypot(to.x, to.z));
      // Nobody turns right round for a glance.
      weight *= 1 - THREE.MathUtils.smoothstep(Math.abs(yaw), 0.95, 1.45);
      // From where the face points already: people stand with their heads a little to one side.
      const facing = V2.set(0, 0, 1).applyQuaternion(this.headRest).applyQuaternion(this.headWay(Q1));
      yaw -= Math.atan2(facing.x, facing.z);
      up = THREE.MathUtils.clamp(up - Math.asin(facing.y), -0.5, 0.5);
    }
    if (about > 0) for (const t of state.turns) { const k = t.bone === 'Neck' || t.bone === 'Head' ? about * (1 - weight) : still; if (k > 0) this.turn(t.bone, t.x * k, t.y * k, t.z * k); }
    if (weight > 0) {
      // The head goes most of the way, the eyes the rest.
      this.turn('Neck', -up * 0.35 * weight, yaw * 0.38 * weight, 0);
      this.turn('Head', -up * 0.45 * weight, yaw * 0.46 * weight, 0);
      state.smile = Math.max(state.smile ?? 0, this.greets * weight);
      state.brow = (state.brow ?? 0) * (1 - weight) + 0.22 * weight;
    }
    // A smile narrows the eyes.
    state.blink = Math.max(state.blink, 0.14 * (state.smile ?? 0) * (1 - 0.6 * weight));
    // Lids that hang at rest lift a little for somebody.
    const lids = this.lids * (1 - 0.35 * weight);
    if (state.lift.lengthSq() > 0) { const hips = this.bones.get('Hips'); if (hips) hips.position.add(state.lift); }
    this.root.updateMatrixWorld(true);
    const eyes = this.materials.eyes.userData.uniforms as { uEyeFrame: { value: THREE.Matrix3 }; uGaze: { value: THREE.Vector4 }; uPupil: { value: number } };
    const head = this.bones.get('Head')!;
    this.headWay(Q1).multiply(this.headRest);
    eyes.uEyeFrame.value.setFromMatrix4(M1.makeRotationFromQuaternion(Q1));
    // The eyes close what the head leaves of the way, each for itself: on somebody near they converge. Their small jumps stay.
    let left = state.gaze[0] - 0.012, right = state.gaze[0] + 0.012;
    if (weight > 0) {
      const to = this.eyesAt(V1).negate().add(this.attend!.at).applyQuaternion(Q2.copy(Q1).invert());
      const reach = (x: number): number => THREE.MathUtils.clamp(Math.atan2(x, to.z), -0.5, 0.5), [side, rise] = state.fixation ?? [0, 0];
      left += (reach(to.x - this.eyes.half) + side - left) * weight;
      right += (reach(to.x + this.eyes.half) + side - right) * weight;
      state.gaze[1] += (THREE.MathUtils.clamp(Math.atan2(to.y, Math.hypot(to.x, to.z)), -0.35, 0.35) + rise - state.gaze[1]) * weight;
    }
    const { face } = this;
    if (face) {
      state.blink += (face.blink - state.blink) * face.own;
      if (face.at && face.eyes > 0) {
        V1.copy(face.at).sub(V2.setFromMatrixPosition(head.matrixWorld)).applyQuaternion(Q2.copy(Q1).invert());
        const yaw = THREE.MathUtils.clamp(Math.atan2(V1.x, V1.z), -0.42, 0.42) + face.drift[0], up = THREE.MathUtils.clamp(Math.atan2(V1.y, Math.hypot(V1.x, V1.z)), -0.3, 0.3) + face.drift[1];
        state.gaze = [state.gaze[0] + (yaw - state.gaze[0]) * face.eyes, state.gaze[1] + (up - state.gaze[1]) * face.eyes];
        left = state.gaze[0] - 0.012; right = state.gaze[0] + 0.012;
      }
    }
    eyes.uGaze.value.set(left, state.gaze[1], right, state.gaze[1]);
    eyes.uPupil.value = state.pupil;
    // The coarser levels have no blink: their lids stand as at rest.
    if (this.lidLines) setLids(this.materials.eyes, this.lidLines, this.level === 0 ? lids + (SHUT - lids) * state.blink : this.lids);
    const bent = this.flex?.read();
    for (const { mesh } of this.meshes) if (mesh.morphTargetInfluences) {
      if (bent) for (const name in bent) { const i = mesh.morphTargetDictionary![name]; if (i !== undefined) mesh.morphTargetInfluences[i] = bent[name]; }
      const { blink, breath, smile, brow } = mesh.morphTargetDictionary as Record<string, number | undefined>;
      if (blink !== undefined) mesh.morphTargetInfluences[blink] = lids + (SHUT - lids) * state.blink;
      if (breath !== undefined) mesh.morphTargetInfluences[breath] = state.breath;
      if (smile !== undefined) mesh.morphTargetInfluences[smile] = state.smile ?? 0;
      if (brow !== undefined) mesh.morphTargetInfluences[brow] = state.brow ?? 0;
      if (face || this.faced) for (const name of face ? Object.keys(face.shapes) : this.faced!) { const i = mesh.morphTargetDictionary![name]; if (i !== undefined) mesh.morphTargetInfluences[i] = face?.shapes[name] ?? 0; }
      if (mesh.visible && mesh.morphTargetDictionary!.walk0 !== undefined) this.swing(mesh);
    }
    this.faced = face && Object.keys(face.shapes);
    this.whistle?.update();
  }

  /** The clothes' own motion: shapes at even steps of the cycle (scripts/assets/humans/cloth_walk.py), read as a closed curve through four of them. */
  private swing(mesh: THREE.Mesh): void {
    const at = mesh.morphTargetDictionary!, to = mesh.morphTargetInfluences!;
    let n = 0;
    while (at[`walk${n}`] !== undefined) to[at[`walk${n++}`]] = 0;
    const { cycle, share } = this.step;
    if (share <= 0) return;
    const x = (cycle - Math.floor(cycle)) * n, i = Math.floor(x), t = x - i, t2 = t * t, t3 = t2 * t;
    [(-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2, (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2].forEach((w, k) => { to[at[`walk${(i - 1 + k + n) % n}`]] += w * share; });
  }

  /** The middle between the eyes, in the figure's metres, as the head stands. */
  private eyesAt(out: THREE.Vector3): THREE.Vector3 {
    return out.copy(this.eyes.at).applyQuaternion(this.headWay(Q2)).add(V2.setFromMatrixPosition(this.bones.get('Head')!.matrixWorld));
  }
  /** How the head is turned from the shipped pose, in the figure's axes. */
  private headWay(out: THREE.Quaternion): THREE.Quaternion {
    return this.bones.get('Head')!.getWorldQuaternion(out).multiply(Q3.copy(this.rest.get('Head')!.toBone).invert());
  }

  /** Turns a bone by small angles (radians) about the figure's own axes: x nods, y looks to its left, z tips to its right. */
  private turn(name: string, x: number, y: number, z: number): void {
    const bone = this.bones.get(name), r = this.rest.get(name);
    if (!bone || !r) return;
    Q1.setFromEuler(E1.set(x, y, z));
    // local' = local * (world^-1 * turn * world)
    Q2.copy(r.toBone).invert().multiply(Q1).multiply(r.toBone);
    bone.quaternion.multiply(Q2);
  }

  setEnvironment(environment: THREE.Texture | null): void {
    for (const material of Object.values(this.materials)) if (material instanceof THREE.MeshStandardMaterial && material.envMap !== environment) { material.envMap = environment; material.needsUpdate = true; }
  }

  dispose(): void {
    this.whistle?.dispose();
    if (!this.twin) { for (const { mesh } of this.meshes) mesh.geometry.dispose(); this.shade?.geometry.dispose(); }
    for (const material of [...Object.values(this.materials), ...this.plain.values()]) material.dispose();
    this.skeleton.dispose();
  }
}
const V1 = new THREE.Vector3(), V2 = new THREE.Vector3(), Q1 = new THREE.Quaternion(), Q2 = new THREE.Quaternion(), Q3 = new THREE.Quaternion(), E1 = new THREE.Euler(), M1 = new THREE.Matrix4();
const IDLE_GAZE = (id: HumanId): [number, number] => {
  const state: IdleState = { turns: [], lift: new THREE.Vector3(), blink: 0, breath: 0.4, gaze: [0, 0], pupil: 0.34 };
  idleOf(id)(0, state);
  return state.gaze;
};

/** Darkness from the baked cover, over whatever lies below. */
function shadeMaterial(): THREE.MeshBasicMaterial {
  const material = new THREE.MeshBasicMaterial({ name: 'Human / contact shade', color: 0x140c08, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2, toneMapped: false, fog: false }); // design-ok: shade
  material.onBeforeCompile = shader => {
    shader.vertexShader = shader.vertexShader.replace('#include <common>', '#include <common>\nattribute vec4 bake;\nvarying float vShade;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvShade = bake.r;');
    shader.fragmentShader = shader.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vShade;').replace('#include <color_fragment>', 'diffuseColor.a *= 0.8 * vShade;');
  };
  material.customProgramCacheKey = () => 'human-shade-v1';
  material.userData.authoredPbr = true;
  material.userData.noAmbientOcclusion = true;
  return material;
}
function flat(mesh: THREE.Mesh): THREE.BufferGeometry {
  const source = mesh.geometry as THREE.BufferGeometry, from = source.getAttribute('position'), data = new Float32Array(from.count * 3), out = new THREE.BufferGeometry();
  for (let i = 0; i < from.count; i++) for (let k = 0; k < 3; k++) data[i * 3 + k] = from.getComponent(i, k);
  out.setAttribute('position', new THREE.BufferAttribute(data, 3).applyMatrix4(mesh.matrixWorld));
  out.setAttribute('bake', source.getAttribute('color'));
  out.setIndex(source.index);
  return out;
}

/**
 * Shapes this show never moves: faces only a directed scene uses, and limbs overhead or sideways, whose share stays under 1 % on the runway. Three.js keeps every
 * shape of a mesh in a float texture, 32 bytes a vertex, and reads all of them for each vertex it draws. Shapes without a name have a number for one.
 */
const UNUSED_SHAPES = /^(browDown|browUp|wide|squint|mouthOpen|lipsPress|soften|jolt|joltCheek|arm(Side|Up)[LR]|thighHigh[LR]|\d+)$/;

/**
 * The mesh in the figure's own space with plain attributes. Quantized positions of a skinned mesh carry their scale in the inverse bind matrices, which differ from mesh to
 * mesh; undone here, all parts share one skeleton. The colour becomes `bake`, so that three does not multiply it into the albedo.
 */
function posed(mesh: THREE.SkinnedMesh, skeleton: THREE.Skeleton): THREE.BufferGeometry {
  const source = mesh.geometry, out = new THREE.BufferGeometry();
  // bone world * inverse bind is the same matrix for every bone in the shipped pose.
  const bones = mesh.skeleton.bones, at = bones.indexOf(skeleton.bones[0]);
  const bake = bones[at].matrixWorld.clone().multiply(mesh.skeleton.boneInverses[at]);
  const float = (attribute: THREE.BufferAttribute | THREE.InterleavedBufferAttribute, size = attribute.itemSize): THREE.BufferAttribute =>
    new THREE.BufferAttribute(valuesOf(attribute, size, new Float32Array(attribute.count * size)), size);
  const position = float(source.getAttribute('position')).applyMatrix4(bake);
  out.setAttribute('position', position);
  out.setAttribute('normal', source.getAttribute('normal'));
  out.setAttribute('uv', source.getAttribute('uv'));
  out.setAttribute('uv1', source.getAttribute('uv1'));
  if (source.getAttribute('uv2')) out.setAttribute('uv2', source.getAttribute('uv2'));
  out.setAttribute('bake', source.getAttribute('color'));
  out.setAttribute('skinIndex', source.getAttribute('skinIndex'));
  out.setAttribute('skinWeight', source.getAttribute('skinWeight'));
  const shapes = Object.entries(mesh.morphTargetDictionary ?? {}).filter(([name]) => !UNUSED_SHAPES.test(name));
  const { position: moves, normal: turns } = source.morphAttributes;
  if (moves && shapes.length) {
    out.userData.shapes = Object.fromEntries(shapes.map(([name], i) => [name, i]));
    const scale = new THREE.Matrix4().extractRotation(bake).scale(new THREE.Vector3().setFromMatrixScale(bake));
    out.morphAttributes.position = shapes.map(([, i]) => moves[i]).map(move => float(move).applyMatrix4(scale));
    if (turns) out.morphAttributes.normal = shapes.map(([, i]) => turns[i]).map(move => { const turn = float(move); for (let i = 0; i < turn.array.length; i++) turn.array[i] *= 2; return turn; });   // stored by halves (pack.mjs)
    out.morphTargetsRelative = true;
  }
  out.setIndex(source.index);
  out.name = source.name;
  return out;
}

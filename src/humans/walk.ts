/**
 * Walking (docs/specs/character-refinement-spec.md section 3): hero humans on their own gait (src/humans/gait.ts), the crowd's and residents' rigs on the
 * same one at the stride of src/city-render/crowd-bake.ts (src/humans/street-gait.ts). Every pose is a function of the cycle, counted in turns from the right heel strike, so any instant can be held.
 */
import * as THREE from 'three';
const WALK_REFERENCE_SPEED = 1.3, WALK_STRIDE_M = 1.5;
import RESTS from '../../assets/human-rest-frames.json';
import SPEC from '../../assets/human-characters.json';
import { bodyOf, type HeroHuman } from './hero';
import { bakeGait, easeHand, readGait, styleOf, type GaitBone, type GaitStyle, type GaitTable } from './gait';

/** Seconds per cycle: the street's walk. */
const PERIOD_S = WALK_STRIDE_M / WALK_REFERENCE_SPEED;

export interface Walk { /** Seconds per cycle. */ period: number; /** Ground covered, metres a second: how fast the floor goes by. */ pace: number }

/** The pace at which the planted foot stands still on the floor: the way the lower foot goes back over one cycle. `feet` gives each foot's height and place along the walk. */
export function walkOf(feet: (cycle: number) => { up: number; along: number }[]): Walk {
  const STEPS = 48;
  let way = 0, last = feet(0);
  for (let i = 1; i <= STEPS; i++) {
    const now = feet(i / STEPS), planted = now[0].up <= now[1].up ? 0 : 1;
    way += last[planted].along - now[planted].along;
    last = now;
  }
  return { period: PERIOD_S, pace: way / PERIOD_S };
}

interface Entry { base?: string; wear?: string; height?: number; actor?: string; macro?: { age?: number }; gait?: Partial<GaitStyle> }

/** Whether somebody's skirt or dress shortens the stride. */
export const skirted = (id: string): boolean => /dress|sarong|skirt|boat-knit$/.test((SPEC.characters as Record<string, Entry>)[id]?.wear ?? '');

/** Local turns of the fingers of hands at ease, or closed by `grip`, for a skeleton in the pose it ships in. */
export function easedFingers(hero: HeroHuman, side: 'Left' | 'Right', grip = 0): [THREE.Bone, THREE.Quaternion][] {
  const place = new Map<string, THREE.Vector3>();
  for (const [name, bone] of hero.bones) place.set(name, bone.parent && place.has(bone.parent.name) ? hero.bind(name)!.position.clone().applyQuaternion(hero.bind(bone.parent.name)!.world).add(place.get(bone.parent.name)!) : hero.bind(name)!.position.clone());
  return [...easeHand(side, bone => place.get(bone), bone => hero.bind(bone)!.world, bone => hero.bones.get(bone)!.parent!.name, grip)].map(([name, turn]) => [hero.bones.get(name)!, turn]);
}

/** Cycles already worked out, by person and manner: somebody who comes back walks as before. */
const TABLES = new Map<string, GaitTable>();

/** A hero human's walk: worked out once for the skeleton, then read from a table. */
export class HeroWalk implements Walk {
  readonly period: number;
  readonly pace: number;
  readonly table: GaitTable;
  private readonly bones: (THREE.Bone | undefined)[];
  private readonly fingers: [THREE.Bone, THREE.Quaternion][] = [];
  private readonly stood: THREE.Quaternion[] = [];
  private readonly stoodAt = new THREE.Vector3();
  /** Metres the shoes reach below the floor in the pose the model ships in, which was set for bare feet. */
  private readonly sunk: number;
  /** Heel and tip of each sole, as points of the foot and of the toes. */
  private readonly ends = {} as Record<'Left' | 'Right', [THREE.Vector3, THREE.Vector3]>;

  constructor(private readonly hero: HeroHuman, options: { dress: boolean; parade?: boolean; standing?: boolean }) {
    const shipped = (RESTS as unknown as Record<string, { bones: Record<string, number[]> } | undefined>)[hero.id]?.bones, named = [...hero.bones.keys()];
    const moved = /^(Hips|Spine\d?|Neck|Head|(Left|Right)(Shoulder|Arm|ForeArm|Hand|UpLeg|Leg|Foot|ToeBase))$/;
    const skeleton: GaitBone[] = named.map(name => {
      const bone = hero.bones.get(name)!, bind = hero.bind(name)!, parent = named.indexOf(bone.parent?.name ?? '');
      const rest = hero.restFrames.get(name) ?? (shipped?.[name] && new THREE.Quaternion().fromArray(shipped[name]));
      if (!rest && moved.test(name)) throw new Error(`${hero.id} has no rest pose for ${name} (node scripts/assets/humans/rest-frames.mjs)`);
      return { name, parent, at: bind.position.clone(), rest: rest?.clone() ?? bind.world.clone() };
    });
    const own = SPEC.characters[hero.id] as Entry, body = SPEC.characters[bodyOf(hero.id)] as Entry, macro = body.macro?.age ?? 0.5;
    const style = styleOf(hero.id, { height: body.height ?? 1.72, age: macro <= 0.5 ? 1 + macro * 48 : 25 + (macro - 0.5) * 130, dress: options.dress, female: body.base === 'female' }, { ...body.gait, ...own.gait });
    if (options.standing) Object.assign(style, { stride: 0, arms: 0, hips: 0, width: 0.18, lean: 0 });
    if (options.parade) {
      style.width *= 0.55;
      style.hips *= 1.45;
      style.arms *= 0.78;
      style.lean *= 0.4;
      style.toeOut *= 0.6;
    }
    const key = [hero.id, options.dress, !!options.parade, !!options.standing].join();
    this.table = TABLES.get(key) ?? bakeGait(skeleton, this.soles(skeleton), style);
    TABLES.set(key, this.table);
    const shod = this.soles(skeleton.map(b => ({ ...b, rest: hero.bind(b.name)!.world })));
    const place = new Map<string, THREE.Vector3>();
    for (const b of skeleton) { const up = place.get(named[b.parent]); place.set(b.name, up ? b.at.clone().applyQuaternion(hero.bind(named[b.parent])!.world).add(up) : b.at.clone()); }
    for (const side of ['Left', 'Right'] as const) {
      const foot = place.get(`${side}Foot`)!, way = place.get(`${side}ToeBase`)!.clone().sub(foot).setY(0).normalize(), low = Math.min(...shod[side].map(p => p.y));
      const along = shod[side].filter(p => p.y < low + 0.03).sort((a, b) => a.dot(way) - b.dot(way)), few = Math.max(1, along.length >> 3);
      const end = (points: THREE.Vector3[], inwards: number, bone: string): THREE.Vector3 => {
        const p = points.reduce((s, q) => s.add(q), new THREE.Vector3()).divideScalar(points.length).addScaledVector(way, inwards).setY(low);
        return p.sub(place.get(bone)!).applyQuaternion(hero.bind(bone)!.world.clone().invert());
      };
      this.ends[side] = [end(along.slice(0, few), 0.015, `${side}Foot`), end(along.slice(-few), -0.02, `${side}ToeBase`)];
    }
    this.sunk = hero.floor - Math.min(...[...shod.Left, ...shod.Right].map(p => p.y));
    this.period = this.table.period;
    this.pace = this.table.pace;
    this.fingers.push(...easedFingers(hero, 'Left'), ...easedFingers(hero, 'Right'));
    this.bones = named.map(name => moved.test(name) ? hero.bones.get(name) : undefined);
  }

  /** For `HeroHuman.update`: the bones at a point of the cycle; `share` below 1 leaves the rest to the pose they stand in, for somebody who sets off or stops. */
  at(cycle: number, share = 1): (bones: Map<string, THREE.Bone>) => void {
    return () => {
      const hips = this.hero.bones.get('Hips')!;
      if (share <= 0) return;
      this.hero.step.cycle = cycle; this.hero.step.share = share;
      if (share < 1) { this.stood.length = 0; for (const bone of this.bones) if (bone) this.stood.push(bone.quaternion.clone()); this.stoodAt.copy(hips.position); }
      const stand = share < 1 ? this.fingers.map(([bone]) => bone.quaternion.clone()) : [];
      readGait(this.table, cycle, this.bones);
      for (const [bone, turn] of this.fingers) bone.quaternion.copy(turn);
      hips.position.y += this.hero.floor;
      if (share >= 1) return;
      let k = 0;
      for (const bone of this.bones) if (bone) bone.quaternion.slerp(this.stood[k++], 1 - share);
      this.fingers.forEach(([bone], i) => bone.quaternion.slerp(stand[i], 1 - share));
      hips.position.lerp(this.stoodAt, 1 - share);
    };
  }

  /** Where the sole is now, in the world. The bones' own matrices end at the figure. Call it once the figure is posed. */
  sole(side: 'Left' | 'Right', heel: THREE.Vector3, tip: THREE.Vector3): void {
    [heel, tip].forEach((out, i) => out.copy(this.ends[side][i]).applyMatrix4(this.hero.bones.get(side + (i ? 'ToeBase' : 'Foot'))!.matrixWorld).applyMatrix4(this.hero.group.matrixWorld));
  }

  /** For somebody who stands in the shipped pose: the shoes on the floor, and hands at ease unless they hold something. The models are fitted with spread fingers. */
  stand(ease: boolean): void {
    this.hero.bones.get('Hips')!.position.y += this.sunk;
    if (ease) for (const [bone, turn] of this.fingers) bone.quaternion.copy(turn);
  }

  /** Points of the shoes or bare feet as they stand in the upright pose. */
  private soles(skeleton: GaitBone[]): Record<'Left' | 'Right', THREE.Vector3[]> {
    const { hero } = this, names = skeleton.map(b => b.name), out = { Left: [] as THREE.Vector3[], Right: [] as THREE.Vector3[] }, inverse = new THREE.Matrix4();
    const place: THREE.Vector3[] = [];
    for (const b of skeleton) place.push(b.parent < 0 ? b.at.clone() : b.at.clone().applyQuaternion(skeleton[b.parent].rest).add(place[b.parent]));
    for (const { part, level, mesh } of hero.meshes) {
      if (level !== 3 || (part !== 'cloth' && part !== 'skin')) continue;
      const position = mesh.geometry.getAttribute('position'), index = mesh.geometry.getAttribute('skinIndex'), weight = mesh.geometry.getAttribute('skinWeight');
      for (let v = 0; v < position.count; v++) {
        let most = 0;
        for (let k = 1; k < 4; k++) if (weight.getComponent(v, k) > weight.getComponent(v, most)) most = k;
        const bone = index.getComponent(v, most), side = /^(Left|Right)(Foot|ToeBase)$/.exec(mesh.skeleton.bones[bone].name)?.[1] as 'Left' | 'Right' | undefined;
        if (!side) continue;
        const i = names.indexOf(mesh.skeleton.bones[bone].name);
        out[side].push(new THREE.Vector3().fromBufferAttribute(position, v).applyMatrix4(inverse.copy(mesh.skeleton.boneInverses[bone])).applyQuaternion(skeleton[i].rest).add(place[i]));
      }
    }
    if (!out.Left.length || !out.Right.length) throw new Error(`${hero.id} has no feet to stand on`);
    return out;
  }
}

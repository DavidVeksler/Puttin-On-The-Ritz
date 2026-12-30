/**
 * The lifeguard's whistle (docs/specs/lifeguard-spec.md section 1): a black pea whistle on a swivel clip and a round white cord. The cord lies round the neck on the skin as it is posed; from the
 * collarbones down two strands hang to the clip and lie on whatever of the chest is in their way. The whistle hangs from there by gravity, swings with her steps and streams back in the water. Everything is
 * a pure function of the pose, of `HeroHuman.step` and of `HeroHuman.stride`, so a frame of a film is the same in any order. Metres in the figure's space.
 */
import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { COLOUR } from '../design-tokens';
import type { HeroHuman } from './hero';
import type { Finish } from './materials';

/** Who wears one. */
const WEARERS: ReadonlySet<string> = new Set(['lifeguard']);
export const wearsWhistle = (id: string): boolean => WEARERS.has(id);

const CORD_R = 0.0019, SIDES = 8;
/** The cord round the neck from the left collarbone over the nape to the middle of the back: across, up and ahead of the neck's joint. The right side mirrors it. */
const NAPE = [[0.050, -0.030, 0.090], [0.060, -0.010, 0.055], [0.064, 0.008, 0.020], [0.061, 0.026, -0.028], [0.045, 0.034, -0.058], [0.022, 0.035, -0.074], [0, 0.034, -0.080]] as const;
/** How far under the neck's joint the clip hangs. */
const DROP = 0.262;
/** The chest under the strands, sampled in a grid across and down: half width, and from how far over the clip's place to how far under it. */
const GRID = { half: 0.10, nx: 19, up: 0.262, down: 0.085, ny: 24 } as const;
const HANG = 11, CLIP_M = 0.027, WHISTLE_M = 0.040, THICK = 0.0085;


interface Moved { bone: THREE.Bone; inverse: THREE.Matrix4; /** From the shipped model to the pose, in the chest's frame. */ now: THREE.Matrix4 }
/** A place on the shipped surface that goes with her: its own place and normal, the bones and shapes of the nearest point of the model. */
interface Cell { mesh: THREE.SkinnedMesh; at: THREE.Vector3; normal: THREE.Vector3; held: { moved: Moved; share: number }[]; shapes: { index: number; by: THREE.Vector3 }[] }

const V = (x = 0, y = 0, z = 0): THREE.Vector3 => new THREE.Vector3(x, y, z);

export class Whistle {
  readonly group = new THREE.Group();
  private readonly cord: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
  private readonly body: THREE.Mesh<THREE.BufferGeometry, THREE.MeshStandardMaterial>;
  private readonly seat: Cell[] = [];
  private readonly seatAt: THREE.Vector3[] = [];
  private readonly seatOut: THREE.Vector3[] = [];
  /** What lies under the grid. */
  private readonly cells: (Cell | undefined)[] = [];
  private readonly bones: Moved[] = [];
  private readonly heights = new Float32Array(GRID.nx * GRID.ny);
  /** How far across and up each cell's point has gone from its place in the grid. */
  private readonly gone = new Float32Array(GRID.nx * GRID.ny * 2);
  /** Middle of the grid's top edge, in the figure's space as the model ships. */
  private readonly origin: THREE.Vector3;
  private readonly chestRest: THREE.Matrix4;
  private readonly strand: number;
  private readonly nodes: THREE.Vector3[];
  private readonly chest = new THREE.Matrix4();
  private readonly back = new THREE.Matrix4();

  constructor(private readonly hero: HeroHuman, finish?: Finish) {
    const surfaces = hero.meshes.filter(m => m.level === 0 && (m.part === 'skin' || m.part === 'cloth')).map(m => m.mesh);
    const neck = V().setFromMatrixPosition(hero.bones.get('Neck')!.matrixWorld);
    this.chestRest = hero.bones.get('Spine2')!.matrixWorld.clone().invert();
    this.origin = V(neck.x, neck.y - DROP + GRID.up, 0);
    const list = facesNear(surfaces, new THREE.Box3(V(neck.x - 0.16, neck.y - DROP - GRID.down - 0.02, -1), V(neck.x + 0.16, neck.y + 0.12, 1)));
    // The seat: evenly along the marks, each point dropped on the outermost surface, from outside towards the neck's own axis.
    const high = list.filter(f => f.box.max.y > neck.y - 0.09), marks = [...NAPE, ...NAPE.slice(0, -1).reverse().map(([x, y, z]) => [-x, y, z] as const)].map(([x, y, z]) => V(neck.x + x, neck.y + y, neck.z + z));
    for (const p of new THREE.CatmullRomCurve3(marks, false, 'centripetal').getSpacedPoints(30)) {
      const nearest = closest(high, p);
      if (!nearest) throw new Error(`${hero.id}: no neck under the whistle's cord`);
      const hit = shoot(high, nearest.at.clone().addScaledVector(nearest.normal, 0.03), nearest.normal.clone().negate(), 0.035) ?? nearest;
      hit.at.addScaledVector(hit.normal, CORD_R + 0.0008);
      this.seat.push(this.cellOf(hit));
      this.seatAt.push(V()); this.seatOut.push(V());
    }
    for (const hit of this.frontOf(list)) this.cells.push(hit && this.cellOf(hit));
    this.nodes = Array.from({ length: this.seat.length + 2 * HANG }, () => V());

    // Long enough for the clip to lie DROP under the neck as she stands in the model.
    this.cells.forEach((cell, k) => { this.heights[k] = cell ? cell.at.z : -1; });
    const first = this.seat[0]!.at.clone(), last = this.seat[this.seat.length - 1]!.at.clone(), low = V(neck.x, neck.y - DROP);
    low.z = this.heightAt(low) + CORD_R;
    const along = (from: THREE.Vector3): number => { let sum = 0; const line = this.lay(from, low, Array.from({ length: HANG + 1 }, () => V())); for (let i = 1; i < line.length; i++) sum += line[i]!.distanceTo(line[i - 1]!); return sum; };
    this.strand = (along(first) + along(last)) / 2;

    const material = whistleMaterial();
    finish?.(material);
    (hero.materials as Record<string, THREE.Material>).whistle = material;
    this.cord = new THREE.Mesh(cordGeometry(this.nodes.length), material);
    this.body = new THREE.Mesh(whistleGeometry(), material);
    this.body.matrixAutoUpdate = false;
    this.group.name = `${hero.id} whistle`;
    this.cord.name = `${hero.id} whistle cord`;
    this.body.name = `${hero.id} whistle`;
    this.cord.geometry.boundingSphere = new THREE.Sphere(V(0, 1, 0), 1.6);
    for (const mesh of [this.cord, this.body]) { mesh.castShadow = mesh.receiveShadow = true; this.group.add(mesh); }
    hero.group.add(this.group);
    this.update();
  }

  /** The surface as it is seen from the front at every cell of the grid, each triangle laid over the cells it covers. */
  private frontOf(list: readonly Face[]): (Hit | undefined)[] {
    const { nx, ny, half, up, down } = GRID, out: (Hit | undefined)[] = Array.from({ length: nx * ny }), dx = 2 * half / (nx - 1), dy = (up + down) / (ny - 1), { x: ox, y: oy } = this.origin;
    for (const f of list) {
      const { a, b, c } = f.t, area = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
      if (Math.abs(area) < 1e-12) continue;
      const i0 = Math.max(0, Math.ceil((f.box.min.x - ox + half) / dx)), i1 = Math.min(nx - 1, Math.floor((f.box.max.x - ox + half) / dx)), j0 = Math.max(0, Math.ceil((oy - f.box.max.y) / dy)), j1 = Math.min(ny - 1, Math.floor((oy - f.box.min.y) / dy));
      for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
        const x = ox - half + i * dx, y = oy - j * dy, v = ((x - a.x) * (c.y - a.y) - (c.x - a.x) * (y - a.y)) / area, w = ((b.x - a.x) * (y - a.y) - (x - a.x) * (b.y - a.y)) / area;
        if (v < 0 || w < 0 || v + w > 1) continue;
        const z = a.z + (b.z - a.z) * v + (c.z - a.z) * w, k = j * nx + i;
        if (z > (out[k]?.at.z ?? -Infinity)) out[k] = hitOf(f, V(x, y, z), 0);
      }
    }
    return out;
  }
  private cellOf({ face, at, normal }: Hit): Cell {
    const { mesh } = face, corner = [face.t.a, face.t.b, face.t.c].map(p => p.distanceToSquared(at)), c = face.corners[corner.indexOf(Math.min(...corner))]!, g = mesh.geometry, si = g.getAttribute('skinIndex'), sw = g.getAttribute('skinWeight'), held: Cell['held'] = [];
    for (let k = 0; k < 4; k++) {
      const share = sw.getComponent(c, k), n = si.getComponent(c, k), bone = mesh.skeleton.bones[n]!;
      if (share < 0.01) continue;
      let moved = this.bones.find(b => b.bone === bone);
      if (!moved) this.bones.push(moved = { bone, inverse: mesh.skeleton.boneInverses[n]!, now: new THREE.Matrix4() });
      held.push({ moved, share });
    }
    const all = held.reduce((sum, h) => sum + h.share, 0);
    for (const h of held) h.share /= all;
    const shapes = (g.morphAttributes.position ?? []).map((move, index) => ({ index, by: V().fromBufferAttribute(move, c) })).filter(s => s.by.lengthSq() > 1e-8);
    return { mesh, at: at.clone(), normal: normal.clone(), held, shapes };
  }

  private acrossOf(i: number): number { return GRID.half * (2 * i / (GRID.nx - 1) - 1); }
  private downOf(j: number): number { return (GRID.up + GRID.down) * j / (GRID.ny - 1); }

  setShadows(cast: boolean): void { this.cord.castShadow = this.body.castShadow = cast; }

  /** Where a place is now, in the chest's frame: shapes, then bones. */
  private carried(cell: Cell, out: THREE.Vector3): THREE.Vector3 {
    const from = Q.copy(cell.at), on = cell.mesh.morphTargetInfluences;
    if (on) for (const { index, by } of cell.shapes) if (Math.abs(on[index]!) > 0.004) from.addScaledVector(by, on[index]!);
    out.set(0, 0, 0);
    for (const { moved, share } of cell.held) out.addScaledVector(W.copy(from).applyMatrix4(moved.now), share);
    return out;
  }

  /** The chest's surface in the frame of the upper spine, as it stands in the shipped model: how far ahead it is at every cell. */
  private readChest(): void {
    this.chest.multiplyMatrices(this.hero.bones.get('Spine2')!.matrixWorld, this.chestRest);
    this.back.copy(this.chest).invert();
    for (const b of this.bones) b.now.multiplyMatrices(this.back, b.bone.matrixWorld).multiply(b.inverse);
    this.cells.forEach((cell, k) => {
      if (!cell) { this.heights[k] = -1; return; }
      this.carried(cell, P);
      this.heights[k] = P.z;
      this.gone[2 * k] = P.x - this.origin.x - this.acrossOf(k % GRID.nx); this.gone[2 * k + 1] = P.y - this.origin.y + this.downOf(Math.floor(k / GRID.nx));
    });
  }
  private heightAt(p: THREE.Vector3): number {
    // The cell that has come to be under `p`, not the one that was there in the model.
    this.read(p.x, p.y, READ);
    return this.read(p.x - READ.x, p.y - READ.y, READ).z;
  }
  /** Shift across and up, and height, at a place of the grid. */
  private read(px: number, py: number, out: THREE.Vector3): THREE.Vector3 {
    const x = THREE.MathUtils.clamp((px - this.origin.x + GRID.half) / (2 * GRID.half) * (GRID.nx - 1), 0, GRID.nx - 1.001), y = THREE.MathUtils.clamp((this.origin.y - py) / (GRID.up + GRID.down) * (GRID.ny - 1), 0, GRID.ny - 1.001);
    const i = Math.floor(x), j = Math.floor(y), u = x - i, v = y - j, k = j * GRID.nx + i;
    const mix = (list: Float32Array, size: number, part: number): number => (list[k * size + part]! * (1 - u) + list[(k + 1) * size + part]! * u) * (1 - v) + (list[(k + GRID.nx) * size + part]! * (1 - u) + list[(k + GRID.nx + 1) * size + part]! * u) * v;
    return out.set(mix(this.gone, 2, 0), mix(this.gone, 2, 1), mix(this.heights, 1, 0));
  }
  /** A taut strand from one place to another over the chest: straight, and round what stands in its way. */
  private lay(from: THREE.Vector3, to: THREE.Vector3, out: THREE.Vector3[]): THREE.Vector3[] {
    const n = out.length - 1;
    out.forEach((p, i) => p.copy(from).lerp(to, i / n));
    for (let round = 0; round < 10; round++) for (let i = 1; i < n; i++) {
      const p = out[i]!;
      if (round) p.z = (p.z + (out[i - 1]!.z + out[i + 1]!.z) / 2) / 2;
      // near the collarbone the skin turns away from the front, and the seat's own height holds
      p.z = Math.max(p.z, this.heightAt(p) + CORD_R * Math.min(1, i / 2));
    }
    return out;
  }

  /** After the bones and shapes of the figure are set. */
  update(): void {
    const { hero, seat, nodes, strand } = this;
    this.group.visible = hero.level < 3;
    if (!this.group.visible) return;
    this.readChest();
    seat.forEach((cell, i) => {
      const out = this.seatOut[i]!.set(0, 0, 0);
      nodes[HANG + i]!.copy(this.carried(cell, this.seatAt[i]!));
      for (const { moved, share } of cell.held) out.addScaledVector(W.copy(cell.normal).transformDirection(moved.now), share);
      out.normalize();
    });
    const a = A.copy(nodes[HANG]!), b = B.copy(nodes[HANG + seat.length - 1]!), middle = M.copy(a).add(b).multiplyScalar(0.5);
    // Which way things hang, in the chest's frame. Lying in the water she goes ahead and the whistle trails; on her back it lies towards her feet.
    const down = D.set(0, -1, 0).transformDirection(this.back), prone = 1 - Math.min(1, Math.max(0, -down.y) / 0.7), w = hero.step, s = hero.stride;
    down.y -= 0.25 + 1.3 * prone;
    const turn = 2 * Math.PI * w.cycle, run = 2 * Math.PI * s.cycle, idle = 0.006 * Math.sin(hero.now * 1.9);
    down.x += w.share * 0.085 * Math.sin(turn - 0.9) + s.share * 0.24 * Math.sin(run - 1.1) + idle;
    down.z += w.share * 0.05 * (0.4 + Math.sin(2 * turn - 0.6)) + s.share * (0.10 + 0.30 * Math.max(0, Math.sin(2 * run - 0.7)));
    down.normalize();
    const reach = Math.sqrt(Math.max(0.01, strand * strand - a.distanceToSquared(b) / 4)), clip = C.copy(middle).addScaledVector(down, reach);
    // On the chest rather than in it, at the length the cord allows.
    for (let k = 0; k < 4; k++) {
      const least = this.heightAt(clip) + CORD_R + 0.001;
      if (clip.z >= least) break;
      const dz = least - middle.z, flat = Math.hypot(clip.x - middle.x, clip.y - middle.y) || 1, room = Math.sqrt(Math.max(1e-4, reach * reach - dz * dz)) / flat;
      clip.set(middle.x + (clip.x - middle.x) * Math.min(1, room), middle.y + (clip.y - middle.y) * Math.min(1, room), least);
    }
    const left = this.lay(a, clip, LINE_A), right = this.lay(b, clip, LINE_B);
    for (let i = 0; i < HANG; i++) { nodes[i]!.copy(left[HANG - i]!); nodes[nodes.length - 1 - i]!.copy(right[HANG - i]!); }
    // Pulled even: the skin's facets under it, and the turn from lying round the neck to hanging, would show as kinks. It is never pulled into her.
    for (let round = 0; round < 8; round++) for (let i = HANG - 5; i < nodes.length - HANG + 5; i++) {
      const p = nodes[i]!.multiplyScalar(0.5).addScaledVector(nodes[i - 1]!, 0.25).addScaledVector(nodes[i + 1]!, 0.25), k = i - HANG;
      if (k >= 0 && k < seat.length) { const deep = P.copy(this.seatAt[k]!).sub(p).dot(this.seatOut[k]!); if (deep > 0) p.addScaledVector(this.seatOut[k]!, deep); }
    }
    for (const p of nodes) p.applyMatrix4(this.chest);
    writeCord(this.cord.geometry, nodes);
    // The whistle under the clip: its foot clears what is under it, its flat side lies to her.
    const foot = F.copy(clip).addScaledVector(down, CLIP_M + WHISTLE_M);
    foot.z = Math.max(foot.z, this.heightAt(foot) + THICK + 0.001, this.heightAt(M.copy(clip).lerp(foot, 0.6)) + THICK + 0.001);
    const y = Y.copy(clip).sub(foot).normalize(), z = Z.set(0.10 * Math.sin(turn * 1 + 0.4) * w.share + 0.35 * Math.sin(run + 0.4) * s.share, 0, 1).addScaledVector(y, 0), x = X.crossVectors(y, z).normalize();
    z.crossVectors(x, y);
    this.body.matrix.makeBasis(x, y, z).setPosition(clip).premultiply(this.chest);
    this.body.matrixWorldNeedsUpdate = true;
  }

  dispose(): void { this.group.removeFromParent(); this.cord.geometry.dispose(); this.body.geometry.dispose(); }
}
const READ = V(), Q = V(), W = V(), P = V(), A = V(), B = V(), C = V(), D = V(), F = V(), M = V(), X = V(), Y = V(), Z = V();
const LINE_A = Array.from({ length: HANG + 1 }, () => V()), LINE_B = Array.from({ length: HANG + 1 }, () => V());

// ---------------------------------------------------------------------------------------------- the shipped surface
interface Face { mesh: THREE.SkinnedMesh; corners: [number, number, number]; t: THREE.Triangle; box: THREE.Box3 }
interface Hit { face: Face; at: THREE.Vector3; normal: THREE.Vector3; far: number }
function facesNear(surfaces: readonly THREE.SkinnedMesh[], room: THREE.Box3): Face[] {
  const out: Face[] = [];
  for (const mesh of surfaces) {
    const at = mesh.geometry.getAttribute('position'), index = mesh.geometry.getIndex()!, p = V(), inside = new Uint8Array(at.count);
    for (let i = 0; i < at.count; i++) inside[i] = room.containsPoint(p.fromBufferAttribute(at, i)) ? 1 : 0;
    for (let i = 0; i < index.count; i += 3) {
      const a = index.getX(i), b = index.getX(i + 1), c = index.getX(i + 2);
      if (!inside[a] || !inside[b] || !inside[c]) continue;
      const t = new THREE.Triangle(V().fromBufferAttribute(at, a), V().fromBufferAttribute(at, b), V().fromBufferAttribute(at, c));
      if (t.getArea() > 1e-10) out.push({ mesh, corners: [a, b, c], t, box: new THREE.Box3().setFromPoints([t.a, t.b, t.c]) });
    }
  }
  return out;
}
const within = ({ min, max }: THREE.Box3, p: THREE.Vector3, far: number): boolean => p.x > min.x - far && p.x < max.x + far && p.y > min.y - far && p.y < max.y + far && p.z > min.z - far && p.z < max.z + far;
const hitOf = (face: Face, at: THREE.Vector3, far: number): Hit => ({ face, at: at.clone(), normal: face.t.getNormal(V()), far });
function closest(list: readonly Face[], p: THREE.Vector3, reach = 0.02): Hit | undefined {
  let best: Face | undefined, least = reach;
  const q = V(), found = V();
  for (const f of list) if (within(f.box, p, least)) { const far = f.t.closestPointToPoint(p, q).distanceTo(p); if (far < least) { least = far; best = f; found.copy(q); } }
  return best ? hitOf(best, found, least) : reach < 0.09 ? closest(list, p, 0.09) : undefined;
}
function shoot(list: readonly Face[], from: THREE.Vector3, way: THREE.Vector3, reach: number): Hit | undefined {
  let best: Face | undefined, least = reach;
  const ray = new THREE.Ray(from, way), q = V(), found = V();
  for (const f of list) if (within(f.box, from, least) && ray.intersectTriangle(f.t.a, f.t.b, f.t.c, true, q)) { const far = q.distanceTo(from); if (far < least) { least = far; best = f; found.copy(q); } }
  return best && hitOf(best, found, least);
}

// ---------------------------------------------------------------------------------------------- the cord and the whistle
function cordGeometry(rings: number): THREE.BufferGeometry {
  const g = new THREE.BufferGeometry(), n = rings * (SIDES + 1), c = new THREE.Color(COLOUR.ivory), index: number[] = [], uv = new Float32Array(n * 2), colour = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) colour.set([c.r, c.g, c.b], i * 3);
  for (let i = 0; i < rings; i++) for (let k = 0; k <= SIDES; k++) uv.set([k / SIDES, 0], (i * (SIDES + 1) + k) * 2);
  for (let i = 0; i + 1 < rings; i++) for (let k = 0; k < SIDES; k++) { const a = i * (SIDES + 1) + k, b = a + SIDES + 1; index.push(a, a + 1, b, b, a + 1, b + 1); }
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3).setUsage(THREE.DynamicDrawUsage));
  g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(n * 3), 3).setUsage(THREE.DynamicDrawUsage));
  // y: metres along the cord, for its braid; the whistle's own parts have none (-1).
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2).setUsage(THREE.DynamicDrawUsage));
  g.setAttribute('color', new THREE.BufferAttribute(colour, 3));
  return g.setIndex(index);
}
const T = V(), T0 = V(), R1 = V(), R2 = V();
function writeCord(g: THREE.BufferGeometry, nodes: readonly THREE.Vector3[]): void {
  const at = g.getAttribute('position'), normal = g.getAttribute('normal'), uv = g.getAttribute('uv');
  let along = 0;
  nodes.forEach((p, i) => {
    T.copy(nodes[Math.min(i + 1, nodes.length - 1)]!).sub(nodes[Math.max(i - 1, 0)]!).normalize();
    // A frame carried along the cord without twist.
    if (!i) R1.set(0, 0, 1); else { along += p.distanceTo(nodes[i - 1]!); R1.applyQuaternion(TURN.setFromUnitVectors(T0, T)); }
    T0.copy(T);
    R1.addScaledVector(T, -R1.dot(T)).normalize();
    R2.crossVectors(T, R1);
    for (let k = 0; k <= SIDES; k++) {
      const a = 2 * Math.PI * k / SIDES, c = Math.cos(a), s = Math.sin(a), v = i * (SIDES + 1) + k, x = R1.x * c + R2.x * s, y = R1.y * c + R2.y * s, z = R1.z * c + R2.z * s;
      at.setXYZ(v, p.x + x * CORD_R, p.y + y * CORD_R, p.z + z * CORD_R); normal.setXYZ(v, x, y, z); uv.setY(v, along);
    }
  });
  at.needsUpdate = normal.needsUpdate = uv.needsUpdate = true;
}
const TURN = new THREE.Quaternion();

/** From the cord's end down along -y, the flat side to -z: ferrule, swivel, snap hook, the whistle's lug, its drum and mouthpiece. */
function whistleGeometry(): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [], black = new THREE.Color(COLOUR.basalt).multiplyScalar(0.55), add = (g: THREE.BufferGeometry, tone = 1): void => {
    const flat = g.index ? g.toNonIndexed() : g, n = flat.getAttribute('position').count, colour = new Float32Array(n * 3), uv = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) { colour.set([black.r * tone, black.g * tone, black.b * tone], i * 3); uv.set([0, -1], i * 2); }
    flat.setAttribute('color', new THREE.BufferAttribute(colour, 3)); flat.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    parts.push(flat);
  };
  add(new THREE.CapsuleGeometry(0.0034, 0.0075, 4, 14).translate(0, -0.0035, 0));
  add(new THREE.CylinderGeometry(0.0024, 0.0030, 0.0040, 14).translate(0, -0.0112, 0), 1.3);
  add(new THREE.TorusGeometry(0.0052, 0.00125, 8, 26).scale(0.78, 1.18, 1).translate(0, -0.0190, 0));
  // The lug stands across the hook.
  add(new THREE.TorusGeometry(0.0030, 0.0011, 8, 18).rotateY(Math.PI / 2).translate(0, -0.0258, 0));
  // Drum and mouthpiece in one outline, with the notch of its window; the drum's middle is under the lug.
  const r = 0.0108, cy = -CLIP_M - r - 0.0006, out = new THREE.Shape(), flat = 0.0085, end = cy - 0.0285, left = -r, right = left + flat;
  out.moveTo(left, cy);
  out.lineTo(left, end); out.lineTo(right - 0.0008, end); out.lineTo(right, end + 0.004);
  out.lineTo(right, cy - 0.0190); out.lineTo(right - 0.0046, cy - 0.0176); out.lineTo(right - 0.0010, cy - 0.0128); out.lineTo(right + 0.0002, cy - r * 0.985);
  out.absarc(0, cy, r, -Math.PI / 2 - 0.16, Math.PI, false);
  add(new THREE.ExtrudeGeometry(out, { depth: 2 * THICK - 0.0026, bevelEnabled: true, bevelThickness: 0.0013, bevelSize: 0.0011, bevelOffset: -0.0011, bevelSegments: 3, curveSegments: 30 }).translate(0, 0, -THICK + 0.0013));
  // Raised rims of the two cheeks.
  for (const s of [1, -1]) add(new THREE.TorusGeometry(r * 0.72, 0.0006, 6, 34).translate(0, cy, s * THICK), 1.15);
  return mergeGeometries(parts)!;
}

function whistleMaterial(): THREE.MeshStandardMaterial {
  const m = new THREE.MeshStandardMaterial({ name: 'Human / whistle', vertexColors: true, roughness: 0.34, metalness: 0, envMapIntensity: 0.6 });
  m.userData.authoredPbr = true;
  m.onBeforeCompile = shader => {
    shader.vertexShader = shader.vertexShader.replace('#include <common>', '#include <common>\nvarying vec2 vCord;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvCord = uv;');
    shader.fragmentShader = shader.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec2 vCord;')
      // A round braid of sixteen strands: two crossed sets of ridges.
      .replace('#include <color_fragment>', /* glsl */`#include <color_fragment>
        float braided = step( -0.5, vCord.y ), ply = 0.0;
        {
          float a = vCord.x * 8.0, b = vCord.y / 0.0016, fade = 1.0 - smoothstep( 0.25, 0.7, max( fwidth( a ), fwidth( b ) ) );
          float one = abs( sin( 3.14159 * ( a + b ) ) ), two = abs( sin( 3.14159 * ( a - b ) ) );
          ply = braided * fade * ( max( one, two ) - 0.8 );
          diffuseColor.rgb *= 1.0 + 0.55 * ply;
        }`)
      .replace('#include <roughnessmap_fragment>', '#include <roughnessmap_fragment>\nroughnessFactor = mix( roughnessFactor, 0.86, braided );');
  };
  m.customProgramCacheKey = () => 'human-whistle-v1';
  return m;
}

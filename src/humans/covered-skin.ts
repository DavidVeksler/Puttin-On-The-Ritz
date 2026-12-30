/**
 * Skin left under clothes. The build cuts away what the clothes cover, but where a sleeve lay against the ribs or a skirt between the thighs it leaves a patch, cut off from the rest of the
 * body, which a moved limb then pushes out through the cloth. One rule for every outfit and body: skin that hangs together with no head or hand, and is mostly shut in (baked openness), is
 * covered. By area: next to none of such a patch is open.
 * A coarse level has fewer points to hang together by, and a bare midriff came loose there: it loses only what lies where the finest level lost something.
 */
import * as THREE from 'three';

const SHUT_IN = 0.3, OPEN = 0.15; // patches bake 0 to 3 % open by area; a shin under a skirt that lies on the lap, well over 15

/** How far from a patch of the finest level a point of a coarser one still belongs to it, metres. */
const SAME_PLACE = 0.02;

/** Takes the covered patches out of a skin geometry's index. Safe to call again. `finest`: the finest level of the same skin, done before. */
export function dropCoveredSkin(mesh: THREE.SkinnedMesh, finest?: THREE.SkinnedMesh): void {
  const { geometry } = mesh, { position, color, skinIndex, skinWeight } = geometry.attributes, index = geometry.index;
  if (geometry.userData.coveredSkinOut || !index || !color || !skinIndex) return;
  geometry.userData.coveredSkinOut = true;
  // Points that were split for a seam of the atlas are one point here.
  const count = position.count, first = new Map<string, number>(), root = new Int32Array(count);
  for (let i = 0; i < count; i++) {
    const key = `${position.getX(i)},${position.getY(i)},${position.getZ(i)}`, seen = first.get(key);
    if (seen === undefined) first.set(key, i);
    root[i] = seen ?? i;
  }
  const find = (i: number): number => { while (root[i] !== i) i = root[i] = root[root[i]]; return i; };
  const corners = index.array;
  for (let t = 0; t < corners.length; t += 3) {
    const a = find(corners[t]);
    root[find(corners[t + 1])] = a; root[find(corners[t + 2])] = a;
  }
  // A hand held against the clothes is as shut in as skin under them, and is never under them.
  const bare = new Set(mesh.skeleton.bones.flatMap((bone, i) => /(^|:)(Head|LeftHand|RightHand)$/.test(bone.name) ? [i] : []));
  const islands = new Map<number, { area: number; open: number; bare: boolean }>();
  for (let i = 0; i < count; i++) {
    const r = find(i);
    let island = islands.get(r);
    if (!island) islands.set(r, island = { area: 0, open: 0, bare: false });
    for (let k = 0; k < 4 && !island.bare; k++) island.bare = bare.has(skinIndex.getComponent(i, k)) && skinWeight.getComponent(i, k) > 0.5;
  }
  // By area, not by point: a foot inside its shoe has thousands of points on its toes, and counted by them a bare calf above it was taken for a patch.
  const u = new THREE.Vector3(), v = new THREE.Vector3(), from = new THREE.Vector3();
  for (let t = 0; t < corners.length; t += 3) {
    const a = corners[t], b = corners[t + 1], c = corners[t + 2], island = islands.get(find(a))!;
    from.fromBufferAttribute(position, a);
    u.fromBufferAttribute(position, b).sub(from);
    v.fromBufferAttribute(position, c).sub(from);
    const area = u.cross(v).length();
    island.area += area;
    if (color.getX(a) + color.getX(b) + color.getX(c) >= 3 * SHUT_IN) island.open += area;
  }
  const covered = new Set<number>();
  for (const [r, island] of islands) if (!island.bare && island.open < OPEN * island.area) covered.add(r);
  // The model ships in its pose, and its points in steps of their own: any bone's matrix makes metres of them.
  const metres = (of: THREE.SkinnedMesh): THREE.Matrix4 => of.skeleton.bones[0].matrixWorld.clone().multiply(of.skeleton.boneInverses[0]);
  const own = metres(mesh), theirs = finest ? metres(finest) : own;
  const point = (i: number, of = mesh, out = new THREE.Vector3()): THREE.Vector3 => out.fromBufferAttribute(of.geometry.attributes.position, i).applyMatrix4(of === mesh ? own : theirs);
  if (finest && finest !== mesh) {
    const lost = (finest.geometry.userData.coveredPoints as number[] | undefined ?? []).map(i => point(i, finest)), p = new THREE.Vector3();
    for (const r of [...covered]) {
      let near = 0, all = 0;
      for (let i = 0; i < count; i++) if (find(i) === r) { all++; point(i, mesh, p); if (lost.some(q => q.distanceToSquared(p) < SAME_PLACE ** 2)) near++; }
      if (near < all / 2) covered.delete(r);
    }
  } else geometry.userData.coveredPoints = Array.from({ length: count }, (_, i) => i).filter(i => covered.has(find(i)));
  if (!covered.size) return;
  const kept: number[] = [];
  for (let t = 0; t < corners.length; t += 3) if (!covered.has(find(corners[t]))) kept.push(corners[t], corners[t + 1], corners[t + 2]);
  geometry.setIndex(kept);
}

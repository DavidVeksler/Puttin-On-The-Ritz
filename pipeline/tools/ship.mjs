// node tools/ship.mjs <id>... exports finished models, texture maps and metadata to out/export/.
import { copyFileSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'; import { resolve } from 'node:path';
import { NodeIO } from '@gltf-transform/core'; import { ALL_EXTENSIONS, EXTMeshoptCompression } from '@gltf-transform/extensions'; import { prune, reorder } from '@gltf-transform/functions'; import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer'; import * as THREE from 'three';
import { launchBrowser } from './browser.mjs';
const args = process.argv.slice(2), extra = args[0] === '--extra' ? args.splice(0, 2)[1] : undefined, people = args, to = resolve('out/export'), lean = 'face+eyes+hair+lean', wears = JSON.parse(readFileSync('people/people.json', 'utf8')), json = f => JSON.parse(readFileSync(f, 'utf8'));
// Who is whom: an entry with `actor` has that person's face, skull and eyes, and may have a cut of its own.
const entries = json('baseline/assets/human-characters.json').characters;
// --extra <street-wardrobe.json>: the crowd's bodies, entries of the cast in other clothes
if (extra) for (const [id, e] of Object.entries(json(extra).characters)) entries[id] = { ...e, look: { ...e.look, cloth: { ...entries[e.actor].look.cloth, ...e.look.cloth } } };
if (!people.length) throw new Error('Provide at least one character id');
const exported = { characters: {} };
const valid = value => typeof value === 'string' && /^[a-z0-9_-]+$/i.test(value);
for (const id of people) {
  if (!valid(id) || !Object.hasOwn(entries, id) || !valid(entries[id].actor ?? id)) throw new Error('Unknown character id');
}
mkdirSync(resolve(to, 'public/models/humans'), { recursive: true });
await MeshoptDecoder.ready; await MeshoptEncoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.decoder': MeshoptDecoder, 'meshopt.encoder': MeshoptEncoder });
const floats = p => p && { size: p.size, data: new Float32Array(Uint8Array.from(Buffer.from(p.data, 'base64')).buffer) }, clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const browser = await launchBrowser({ headless: true }), page = await browser.newPage(); page.on('pageerror', e => console.log('PAGE', e.message));
await page.goto('http://127.0.0.1:5389/', { waitUntil: 'load' }); await page.waitForFunction(() => window.bench, undefined, { timeout: 60000 }); await page.evaluate(e => window.bench.add(e), entries);
/** A model straight from the builder has one skin for all its meshes; a packed one has one a mesh, whose binds hold where that mesh's whole numbers lie. */
const ownSkin = (doc, node) => {
  const skin = node.getSkin(); if (doc.getRoot().listNodes().filter(n => n.getSkin() === skin).length < 2) return skin;
  const own = doc.createSkin(node.getName()).setInverseBindMatrices(skin.getInverseBindMatrices()); if (skin.getSkeleton()) own.setSkeleton(skin.getSkeleton()); for (const j of skin.listJoints()) own.addJoint(j); node.setSkin(own); return own;
};
for (const id of people) {
  const who = entries[id].actor ?? id, cutOf = (wears[id] ?? wears[who]).cut, made = await page.evaluate(([id, look]) => window.bench.parts(id, look), [id, lean]), doc = await io.read(`baseline/public/models/humans/${id}.glb`), root = doc.getRoot(), buffer = root.listBuffers()[0];
  if (root.listNodes().some(n => n.getExtras().lids)) throw new Error(`${id}: baseline holds a model that is finished already; put the packed one there (Concordia scripts/assets/humans/pack.mjs)`);
  const acc = (type, array, normalized = false) => doc.createAccessor().setType(type).setArray(array).setNormalized(normalized).setBuffer(buffer);
  root.listNodes().find(n => n.getExtras().headTurn).setExtras({ ...root.listNodes().find(n => n.getExtras().headTurn).getExtras(), lids: made.lids });
  for (const m of made.meshes) {
    const node = root.listNodes().find(n => n.getMesh() && (n.getName() === m.name || n.getMesh().getName() === m.name)); if (!node) throw new Error(`${id}: no ${m.name}`);
    const prim = node.getMesh().listPrimitives()[0], skin = ownSkin(doc, node), joint = skin.listJoints()[0], own = Object.fromEntries(Object.entries(m.attributes).map(([n, a]) => [n, floats(a)])), count = own.position.data.length / 3;
    const world = new THREE.Matrix4().fromArray(joint.getWorldMatrix()), into = world.clone().multiply(new THREE.Matrix4().fromArray(skin.getInverseBindMatrices().getElement(0, []))), v = new THREE.Vector3();
    const open = Uint16Array.from(own.uv1.data, x => Math.round(clamp(x, 0, 1) * 65535)), bake = Uint8Array.from(own.bake.data, x => Math.round(clamp(x, 0, 1) * 255));
    if (m.part === 'skin') {
      // The same points in the same order: only the shade is new, and on the coarser levels where the lids stand.
      const P = prim.getAttribute('POSITION'), back = into.clone().invert(), array = P.getArray().slice(), limit = array instanceof Int16Array ? 32767 : 1; let far = 0, moved = 0;
      if (P.getCount() !== count) throw new Error(`${id} ${m.name}: another build`);
      for (let i = 0; i < count; i++) {
        v.fromArray(P.getElement(i, [])).applyMatrix4(into); const d = v.distanceTo(new THREE.Vector3().fromArray(own.position.data, i * 3)); far = Math.max(far, d);
        if (d > 2e-5) { moved++; v.fromArray(own.position.data, i * 3).applyMatrix4(back).toArray().forEach((x, k) => { array[i * 3 + k] = limit > 1 ? Math.round(clamp(x, -1, 1) * limit) : x; }); }
      }
      if (far > (m.level ? 0.012 : 1e-4)) throw new Error(`${id} ${m.name}: points off by ${(far * 1000).toFixed(2)} mm`);
      if (moved) prim.setAttribute('POSITION', acc('VEC3', array, P.getNormalized()));
      prim.setAttribute('TEXCOORD_1', acc('VEC2', open, true)).setAttribute('COLOR_0', acc('VEC4', bake, true)); console.log(m.name, 'lids moved', moved, 'points, most', (far * 1000).toFixed(2), 'mm'); continue;
    }
    const box = new THREE.Box3(); for (let i = 0; i < count; i++) box.expandByPoint(v.fromArray(own.position.data, i * 3));
    const middle = box.getCenter(new THREE.Vector3()), size = Math.max(...box.getSize(new THREE.Vector3()).toArray()) / 2, whole = (a, off) => Int16Array.from(a, (x, i) => Math.round(clamp((x - off[i % 3]) / size, -1, 1) * 32767));
    for (const name of prim.listSemantics()) prim.setAttribute(name, null);
    for (const t of prim.listTargets()) prim.removeTarget(t);
    const uv = own.uv.data, unit = uv.every(x => x >= 0 && x <= 1);
    prim.setAttribute('POSITION', acc('VEC3', whole(own.position.data, middle.toArray()), true)).setAttribute('NORMAL', acc('VEC3', Int16Array.from(own.normal.data, x => Math.round(clamp(x, -1, 1) * 32767)), true))
      .setAttribute('TEXCOORD_0', unit ? acc('VEC2', Uint16Array.from(uv, x => Math.round(x * 65535)), true) : acc('VEC2', uv)).setAttribute('TEXCOORD_1', acc('VEC2', open, true)).setAttribute('COLOR_0', acc('VEC4', bake, true))
      .setAttribute('JOINTS_0', acc('VEC4', Uint8Array.from(own.skinIndex.data))).setAttribute('WEIGHTS_0', acc('VEC4', Uint8Array.from(own.skinWeight.data, x => Math.round(x * 255)), true));
    if (own.uv2) prim.setAttribute('TEXCOORD_2', acc('VEC2', Uint16Array.from(own.uv2.data, x => Math.round(clamp(x, 0, 1) * 65535)), true));
    prim.setIndices(acc('SCALAR', (count > 65535 ? Uint32Array : Uint16Array).from(floats(m.index).data)));
    // every shape of the face, not the blink alone: brows follow a smile and a frown
    if (m.shapes) { for (const [name, d] of m.shapes) prim.addTarget(doc.createPrimitiveTarget(name).setAttribute('POSITION', acc('VEC3', whole(floats(d).data, [0, 0, 0]), true))); node.getMesh().setExtras({ ...node.getMesh().getExtras(), targetNames: m.shapes.map(x => x[0]) }).setWeights(m.shapes.map(() => 0)); } else { node.getMesh().setWeights([]); const { targetNames, ...rest } = node.getMesh().getExtras(); node.getMesh().setExtras(rest); }
    // where this mesh's whole numbers lie in metres is part of its inverse binds, as in the other parts
    const lay = new THREE.Matrix4().makeTranslation(middle).scale(new THREE.Vector3(size, size, size)), binds = new Float32Array(skin.listJoints().length * 16);
    skin.listJoints().forEach((j, i) => new THREE.Matrix4().fromArray(j.getWorldMatrix()).invert().multiply(lay).toArray(binds, i * 16)); skin.setInverseBindMatrices(acc('MAT4', binds));
    console.log(m.name, m.index ? floats(m.index).data.length / 3 : 0, 'triangles');
  }
  await doc.transform(prune({ keepAttributes: true, keepLeaves: true }), reorder({ encoder: MeshoptEncoder, target: 'size' }));
  doc.createExtension(EXTMeshoptCompression).setRequired(true).setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });
  const out = resolve(to, `public/models/humans/${id}.glb`), maps = resolve(to, 'public/textures/humans'), cut = JSON.parse(readFileSync(`out/shared/${cutOf}.json`, 'utf8')), tint = JSON.parse(readFileSync(`out/${who}/tint.json`, 'utf8')); mkdirSync(maps, { recursive: true });
  if (!valid(cut.sheet)) throw new Error('Invalid strand sheet name');
  await io.write(out, doc); copyFileSync(`out/${who}/face-color-shared.ktx2`, `${maps}/${who}-face.ktx2`); copyFileSync(`out/${who}/face-detail-shared.ktx2`, `${maps}/${who}-face-detail.ktx2`); copyFileSync(`out/shared/${cut.sheet}.ktx2`, `${maps}/cut-${cut.sheet}.ktx2`);
  console.log(id, (statSync(out).size / 1e6).toFixed(2), 'MB, was', (statSync(`baseline/public/models/humans/${id}.glb`).size / 1e6).toFixed(2));
  exported.characters[id] = {
    ...entries[id],
    displayName: wears[who]?.displayName ?? entries[who].displayName,
    finish: { body: tint.body, tint: tint.tint.map(x => +x.toFixed(4)), sheet: 'cut-' + cut.sheet, ends: cut.ends },
    look: { ...entries[id].look, brow: made.brow, lash: made.lash, hair: made.hair }
  };
}
writeFileSync(resolve(to, 'human-characters.json'), JSON.stringify(exported, null, 2) + '\n');
await browser.close();

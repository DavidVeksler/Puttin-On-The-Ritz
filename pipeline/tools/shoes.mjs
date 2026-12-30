// node tools/shoes.mjs <model.glb> <donor.glb> [out.glb]   Gives a finished model the shoes of another build of the same person.
// The clothes stay as they are. The skin comes from the donor, because it is cut to the shoes that cover it.
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, EXTMeshoptCompression } from '@gltf-transform/extensions';
import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';

const SHOES = 2;          // the garment's place in human_garment.py SLOTS: whole part of its cloth u over 10
const [into, donor, to = into] = process.argv.slice(2);
await MeshoptDecoder.ready;
await MeshoptEncoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.decoder': MeshoptDecoder, 'meshopt.encoder': MeshoptEncoder });
const doc = await io.read(into), other = await io.read(donor);
const partsOf = d => new Map(d.getRoot().listNodes().filter(n => n.getMesh()).map(n => [/_lod\d/.test(n.getName()) ? n.getName() : n.getMesh().getName(), n]));
const mine = partsOf(doc), theirs = partsOf(other);
/** Whole numbers to metres: a scale and an offset, the same for every joint of a skin in its bind pose. */
const metre = node => {
  const m = node.getSkin().getInverseBindMatrices().getElement(0, []), w = node.getSkin().listJoints()[0].getWorldMatrix(), p = [];
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) p.push([0, 1, 2, 3].reduce((s, k) => s + w[k * 4 + r] * m[c * 4 + k], 0));
  if ([1, 2, 4, 6, 8, 9].some(i => Math.abs(p[i]) > 1e-3 * Math.abs(p[0]))) throw new Error('a turned bind pose');
  return { size: [p[0], p[5], p[10]], at: p.slice(12, 15) };
};
const names = node => node.getSkin().listJoints().map(j => j.getName());
for (const [name, node] of mine) {
  const kind = /^(cloth|skin)_lod\d/.exec(name)?.[1], from = theirs.get(name);
  if (!kind) continue;
  const a = metre(node), b = metre(from), joints = names(from).map(j => names(node).indexOf(j));
  if (joints.includes(-1)) throw new Error(name + ': not the same skeleton');
  const p = node.getMesh().listPrimitives()[0], q = from.getMesh().listPrimitives()[0];
  const keep = (prim, test) => {
    const index = prim.getIndices().getArray(), uv = prim.getAttribute('TEXCOORD_0'), at = new Map(), tris = [];
    for (let i = 0; i < index.length; i += 3) {
      if (!test(Math.floor(uv.getElement(index[i], [])[0] / 10 + 1e-4))) continue;
      for (let k = 0; k < 3; k++) { const v = index[i + k]; if (!at.has(v)) at.set(v, at.size); tris.push(at.get(v)); }
    }
    return { points: [...at.keys()], tris };
  };
  const own = keep(p, g => kind === 'cloth' && g !== SHOES), theirsKept = keep(q, g => kind === 'skin' || g === SHOES), n = own.points.length;
  const merge = (mineOf, theirsOf, how, delta) => {
    if (!mineOf || !theirsOf) throw new Error(name + ': ' + how + ' is missing in one of the models');
    const size = mineOf.getElementSize(), Type = mineOf.getArray().constructor, out = new Type((n + theirsKept.points.length) * size), e = [];
    // Unnormalised storage: each accessor converts to and from its own whole numbers.
    const array = mineOf.clone().setArray(out);
    own.points.forEach((v, i) => array.setElement(i, mineOf.getElement(v, e)));
    theirsKept.points.forEach((v, i) => {
      theirsOf.getElement(v, e);
      if (how === 'POSITION') for (let k = 0; k < 3; k++) e[k] = (e[k] * b.size[k] + (delta ? 0 : b.at[k] - a.at[k])) / a.size[k];
      if (/^JOINTS/.test(how)) for (let k = 0; k < 4; k++) e[k] = joints[e[k]];
// A lace may stand a hair outside the box the model's whole numbers span.
      if (how === 'POSITION' && mineOf.getNormalized()) for (let k = 0; k < 3; k++) {
        const over = (Math.abs(e[k]) - 1) * a.size[k];
        if (over > 0.004) throw new Error(`${name}: ${(over * 1000).toFixed(1)} mm outside the model's range`);
        e[k] = Math.max(-1, Math.min(1, e[k]));
      }
      array.setElement(n + i, e);
    });
    return array;
  };
  for (const s of p.listSemantics()) p.setAttribute(s, merge(p.getAttribute(s), q.getAttribute(s), s));
  p.listTargets().forEach((t, i) => { const u = q.listTargets()[i]; for (const s of t.listSemantics()) t.setAttribute(s, merge(t.getAttribute(s), u?.getAttribute(s), s, true)); });
  const tris = [...own.tris, ...theirsKept.tris.map(v => v + n)], Index = n + theirsKept.points.length > 65535 ? Uint32Array : Uint16Array;
  p.setIndices(p.getIndices().clone().setArray(new Index(tris)));
  console.log(name, 'kept', own.tris.length / 3, 'took', theirsKept.tris.length / 3);
}
const { prune } = await import('@gltf-transform/functions');
await doc.transform(prune({ keepAttributes: true, keepLeaves: true, keepExtras: true }));
doc.createExtension(EXTMeshoptCompression).setRequired(true).setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });
await io.write(to, doc);

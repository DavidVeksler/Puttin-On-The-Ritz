// Stage 5 of the hero humans: compress <id>.glb from the cache into out/public/models/humans/<id>.glb.
//   node tools/pack.mjs [id ...]
// Positions keep 16 bits (a lash is 0.17 mm wide), UVs in metres stay floats, the open direction and the baked light take 8 to 10 bits.
import { NodeIO, PropertyType } from '@gltf-transform/core';
import { ALL_EXTENSIONS, EXTMeshoptCompression } from '@gltf-transform/extensions';
import { dedup, prune, quantize, reorder, weld } from '@gltf-transform/functions';
import { MeshoptDecoder, MeshoptEncoder } from 'meshoptimizer';
import { existsSync, mkdirSync, readFileSync, statSync } from 'node:fs';

const spec = JSON.parse(readFileSync('assets/human-characters.json', 'utf8')).characters;
const ids = process.argv.slice(2).length ? process.argv.slice(2) : Object.keys(spec);
await MeshoptEncoder.ready; await MeshoptDecoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.encoder': MeshoptEncoder, 'meshopt.decoder': MeshoptDecoder });
mkdirSync('out/public/models/humans', { recursive: true });
/** A change of direction needs eight bits and no more. */
const coarse = accessor => accessor.setNormalized(true).setArray(Int8Array.from(accessor.getArray(), v => Math.round(Math.max(-1, Math.min(1, v / 2)) * 127 / 3) * 3));
/** An expression turns the skin as well as moving it: the change of normal of every point of a shape, the points of a texture seam taken together. */
const lean = (primitive, target) => {
  const at = primitive.getAttribute('POSITION').getArray(), move = target.getAttribute('POSITION').getArray(), index = primitive.getIndices().getArray(), count = at.length / 3, own = new Int32Array(count), seen = new Map();
  for (let i = 0; i < count; i++) { const key = `${Math.round(at[i * 3] * 2e5)},${Math.round(at[i * 3 + 1] * 2e5)},${Math.round(at[i * 3 + 2] * 2e5)}`; if (!seen.has(key)) seen.set(key, i); own[i] = seen.get(key); }
  const normals = p => {
    const n = new Float64Array(count * 3);
    for (let i = 0; i < index.length; i += 3) {
      const [a, b, c] = [index[i] * 3, index[i + 1] * 3, index[i + 2] * 3], u = [0, 1, 2].map(k => p[b + k] - p[a + k]), v = [0, 1, 2].map(k => p[c + k] - p[a + k]);
      const f = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
      for (const q of [index[i], index[i + 1], index[i + 2]]) for (let k = 0; k < 3; k++) n[own[q] * 3 + k] += f[k];
    }
    for (let i = 0; i < count; i++) { const l = Math.hypot(n[i * 3], n[i * 3 + 1], n[i * 3 + 2]) || 1; for (let k = 0; k < 3; k++) n[i * 3 + k] /= l; }
    return n;
  };
  const before = normals(at), after = normals(at.map((v, i) => v + move[i])), out = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) for (let k = 0; k < 3; k++) out[i * 3 + k] = after[own[i] * 3 + k] - before[own[i] * 3 + k];
  return out;
};
for (const id of ids) {
  const source = `cache/humans/${id}.glb`;
  if (!existsSync(source)) continue;
  const doc = await io.read(source);
  for (const mesh of doc.getRoot().listMeshes()) {
    const names = mesh.getExtras().targetNames ?? [];
    if (!/^skin/.test(mesh.getName()) || !names.includes('smile')) continue;
    const primitive = mesh.listPrimitives()[0], buffer = doc.getRoot().listBuffers()[0];
    primitive.listTargets().forEach((target, i) => target.setAttribute('NORMAL', doc.createAccessor().setType('VEC3').setArray(coarse({ setNormalized: () => ({ setArray: v => v }), getArray: () => ['smile', 'brow'].includes(names[i]) ? lean(primitive, target) : new Float32Array(primitive.getAttribute('POSITION').getCount() * 3) })).setNormalized(true).setBuffer(buffer)));
  }
  // The cloth of the walk (cloth_walk.py), when it was worked out on this very build: the settled cloth, and shapes round the cycle beside `breath`.
  const cloth = source.replace('.glb', '-cloth');
  if (existsSync(`${cloth}.json`) && statSync(`${cloth}.json`).mtimeMs > statSync(source).mtimeMs) {
    const { meshes } = JSON.parse(readFileSync(`${cloth}.json`, 'utf8')), raw = readFileSync(`${cloth}.bin`), values = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
    const buffer = doc.getRoot().listBuffers()[0];
    let at = 0;
    for (const { name, count, shapes } of meshes) {
      const mesh = doc.getRoot().listMeshes().find(m => m.getName() === name), primitive = mesh.listPrimitives()[0];
      if (primitive.getAttribute('POSITION').getCount() !== count) throw new Error(`${id} ${name}: the cloth of another build`);
      const take = (grain = 0) => { const part = values.slice(at, at + count * 3); at += count * 3; if (grain) for (let i = 0; i < part.length; i++) part[i] = Math.round(part[i] / grain) * grain; return doc.createAccessor().setType('VEC3').setArray(part).setBuffer(buffer); };
      primitive.setAttribute('POSITION', take()).setAttribute('NORMAL', take());
      if (!shapes) continue;
      const names = [...(mesh.getExtras().targetNames ?? [])];
      for (const target of primitive.listTargets()) if (!target.getAttribute('NORMAL')) target.setAttribute('NORMAL', doc.createAccessor().setType('VEC3').setArray(new Float32Array(count * 3)).setBuffer(buffer));
      for (let k = 0; k < shapes; k++) { primitive.addTarget(doc.createPrimitiveTarget(`walk${k}`).setAttribute('POSITION', take(0.0007)).setAttribute('NORMAL', coarse(take()))); names.push(`walk${k}`); }
      mesh.setExtras({ ...mesh.getExtras(), targetNames: names });
      mesh.setWeights(names.map(() => 0));
    }
  }
  // Corrective shapes of the shoulders and hips (flex.py), when they were worked out on this very build.
  const flex = source.replace('.glb', '-flex');
  if (existsSync(`${flex}.json`) && statSync(`${flex}.json`).mtimeMs > statSync(source).mtimeMs) {
    const raw = readFileSync(`${flex}.bin`), values = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength)), buffer = doc.getRoot().listBuffers()[0];
    let at = 0;
    for (const { name, count, shapes } of JSON.parse(readFileSync(`${flex}.json`, 'utf8')).meshes) {
      const mesh = doc.getRoot().listMeshes().find(m => m.getName() === name), primitive = mesh.listPrimitives()[0], names = [...(mesh.getExtras().targetNames ?? [])];
      if (primitive.getAttribute('POSITION').getCount() !== count) throw new Error(`${id} ${name}: the shapes of another build`);
      const take = (grain = 0) => { const part = values.slice(at, at + count * 3); at += count * 3; if (grain) for (let i = 0; i < part.length; i++) part[i] = Math.round(part[i] / grain) * grain; return doc.createAccessor().setType('VEC3').setArray(part).setBuffer(buffer); };
      for (const target of primitive.listTargets()) if (!target.getAttribute('NORMAL')) target.setAttribute('NORMAL', coarse(doc.createAccessor().setType('VEC3').setArray(new Float32Array(count * 3)).setBuffer(buffer)));
      for (const shape of shapes) { primitive.addTarget(doc.createPrimitiveTarget(shape).setAttribute('POSITION', take(0.0001)).setAttribute('NORMAL', coarse(take()))); names.push(shape); }
      mesh.setExtras({ ...mesh.getExtras(), targetNames: names });
      mesh.setWeights(names.map(() => 0));
    }
  }
  // Interpolation in the decimation can leave the stored direction a hair outside 0..1.
  for (const mesh of doc.getRoot().listMeshes()) for (const primitive of mesh.listPrimitives()) {
    for (const name of ['TEXCOORD_1', 'TEXCOORD_2']) {
      const open = primitive.getAttribute(name), values = open?.getArray();
      if (values) open.setArray(values.map(v => Math.min(1, Math.max(0, v))));
    }
  }
  await doc.transform(weld(), dedup({ propertyTypes: [PropertyType.ACCESSOR, PropertyType.MESH] }), prune({ keepAttributes: true, keepLeaves: true }),
    reorder({ encoder: MeshoptEncoder, target: 'size' }),
    quantize({ quantizePosition: 16, quantizeNormal: 10, quantizeTexcoord: 13, quantizeColor: 8, quantizeWeight: 8, quantizationVolume: 'mesh' }));
  doc.createExtension(EXTMeshoptCompression).setRequired(true).setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });
  const target = `out/public/models/humans/${id}.glb`;
  await io.write(target, doc);
  const triangles = doc.getRoot().listMeshes().map(m => `${m.getName()} ${m.listPrimitives()[0].getIndices().getCount() / 3}`).join(', ');
  console.log(`${id}: ${(statSync(target).size / 1e6).toFixed(2)} MB; ${triangles}`);
}
console.log('Next: node tools/to_pipeline.mjs <id>, for the face maps, eyes and hair of ../pipeline.');

// node tools/shapes.mjs <before folder> <after folder>   Every shape a face had must still be there after tools/ship.mjs.
import { existsSync, readdirSync } from 'node:fs'; import { NodeIO } from '@gltf-transform/core'; import { ALL_EXTENSIONS } from '@gltf-transform/extensions'; import { MeshoptDecoder } from 'meshoptimizer';
await MeshoptDecoder.ready; const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.decoder': MeshoptDecoder }), [a, b] = process.argv.slice(2);
const of = async f => Object.fromEntries((await io.read(f)).getRoot().listNodes().filter(n => n.getMesh()).map(n => [n.getName(), (n.getMesh().getExtras().targetNames ?? []).slice(0, n.getMesh().listPrimitives()[0].listTargets().length)]));
let bad = 0, checked = 0; for (const f of readdirSync(b).filter(f => f.endsWith('.glb') && existsSync(`${a}/${f}`))) { checked++; const x = await of(`${a}/${f}`), y = await of(`${b}/${f}`); for (const k in x) if (x[k].some(n => !y[k]?.includes(n))) { bad++; console.log(f, k, 'lost', x[k].filter(n => !y[k]?.includes(n)).join(' ')); } }
if (!checked) throw new Error('No matching models');
console.log(bad ? `${bad} meshes lost shapes` : 'every shape kept'); process.exitCode = bad ? 1 : 0;

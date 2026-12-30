// Hands a built person to the finishing stage: node tools/to_pipeline.mjs <id> [--cut short] [--name "Shown name"]
// Copies the packed model, the three skin maps and the entry into ../pipeline/baseline and adds the person to ../pipeline/people/people.json. Then, in ../pipeline: npm run example -- <id>
import { copyFileSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..'), pipeline = join(root, '..', 'pipeline');
const args = process.argv.slice(2), option = name => { const i = args.indexOf(`--${name}`); return i < 0 ? undefined : args.splice(i, 2)[1]; };
const cut = option('cut') ?? 'short', shown = option('name'), [id] = args;
const read = f => JSON.parse(readFileSync(f, 'utf8'));
const entry = read(join(root, 'assets/human-characters.json')).characters[id ?? ''];
if (!entry) throw new Error('Usage: node tools/to_pipeline.mjs <id of assets/human-characters.json> [--cut short] [--name "Shown name"]');
if (entry.actor) throw new Error(`${id} wears the body of ${entry.actor}, which has no skin maps of its own: hand over ${entry.actor}`);
const files = [`models/humans/${id}.glb`, ...['color', 'normal', 'mask'].map(m => `textures/humans/${id}-${m}.ktx2`)];
for (const f of files) if (!existsSync(join(root, 'out/public', f))) throw new Error(`out/public/${f} is missing: build ${id} first`);

const displayName = shown ?? entry.displayName ?? id[0].toUpperCase() + id.slice(1);
const { finish, ...plain } = entry;                       // the finish belongs to a published model, not to this one
// The pipeline's list is laid out by hand: this person gets one line at its end, or its old line back.
const book = join(pipeline, 'baseline/assets/human-characters.json'), line = `  ${JSON.stringify(id)}: ${JSON.stringify({ displayName, ...plain })}`;
let text = readFileSync(book, 'utf8').replaceAll('\r\n', '\n');
const old = new RegExp(`^  "${id}": .*?(,?)$`, 'm').exec(text);
text = old ? text.slice(0, old.index) + line + old[1] + text.slice(old.index + old[0].length) : text.replace(/\n ?\}\s*\n\}\s*$/, () => `,\n${line}\n }\n}\n`);
let good;
try { good = JSON.parse(text).characters[id]; } catch { /* an entry of several lines */ }
if (!good) throw new Error(`${id}: the pipeline has a hand-made entry of that name. Use another id`);

for (const f of files) copyFileSync(join(root, 'out/public', f), join(pipeline, 'baseline/public', f));
writeFileSync(book, text);
const list = join(pipeline, 'people/people.json'), people = read(list);
people[id] = { displayName, cut, body: 'own', from: 'model' };
writeFileSync(list, `${JSON.stringify(people, null, 2)}\n`);
console.log(`${id} is in ../pipeline with the haircut "${cut}". There: npm run example -- ${id}`);

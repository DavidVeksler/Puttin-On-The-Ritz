// npm run example [-- <id>]: finishes the bundled lookout, or a person that ../generator/tools/to_pipeline.mjs handed over.
import { readFileSync } from 'node:fs';
import { createServer } from 'vite';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const run = async (command, ...args) => {
  console.log(command, ...args);
  const { stdout, stderr } = await promisify(execFile)(command, args);
  if (stdout) console.log(stdout.trim());
  if (stderr) console.warn(stderr.trim());
};
const python = process.env.PYTHON || 'python';
const id = process.argv[2] ?? 'lookout';
const { cut } = JSON.parse(readFileSync('people/people.json', 'utf8'))[id] ?? {};
if (!cut) throw new Error(`${id} is not in people/people.json`);
const server = await createServer({ server: { host: '127.0.0.1', port: 5389, strictPort: true } });
try {
  await server.listen();
  await run(python, 'tools/hair.py', 'cut', cut);
  await run(python, 'tools/hair.py', 'sheets');
  await run(python, 'tools/pack.py', 'shared');
  await run(python, 'tools/from_model.py', id);
  await run(process.execPath, 'tools/ship.mjs', id);
  await run(process.execPath, 'tools/shapes.mjs', 'baseline/public/models/humans', 'out/export/public/models/humans');
  await run(python, 'tools/look.py', 'out/comparison.jpg', 'studio', id);
} finally {
  await server.close();
}

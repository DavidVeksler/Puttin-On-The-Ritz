// Contact sheets: node scripts/inspect/sheet.mjs <out.png> '<json of shots>' [columns]. Needs FFmpeg. A shot is an argument of bench.shoot.
import { execFileSync } from "node:child_process";
import { mkdirSync, rmSync, readFileSync, existsSync } from "node:fs";
import { dirname } from "node:path";
import { openBench } from "./open.mjs";
const [out, list, columns = 4] = process.argv.slice(2);
const shots = JSON.parse(existsSync(list) ? readFileSync(list, "utf8") : list);
const bench = await openBench({ models: process.env.MODELS }),
  dir = out + ".parts";
mkdirSync(dir, { recursive: true });
mkdirSync(dirname(out), { recursive: true });
let n = 0;
for (const s of shots)
  await bench.shoot(s, `${dir}/${String(n++).padStart(4, "0")}.png`);
if (bench.said.length)
  console.log([...new Set(bench.said)].slice(0, 8).join("\n"));
await bench.close();
execFileSync("ffmpeg", [
  "-v",
  "error",
  "-y",
  "-i",
  `${dir}/%04d.png`,
  "-vf",
  `tile=${Math.min(columns, n)}x${Math.ceil(n / columns)}`,
  "-frames:v",
  "1",
  out,
]);
rmSync(dir, { recursive: true });

// node tools/shoot.mjs <list.json> [size]   each entry: { "file": "...", ...request }; pictures go to out/. Needs `npm run dev`.
import { mkdirSync, readFileSync } from 'node:fs'; import { dirname, resolve, sep } from 'node:path';
import { launchBrowser } from './browser.mjs';
const list = JSON.parse(readFileSync(process.argv[2], 'utf8')), size = Number(process.argv[3] ?? 1024), browser = await launchBrowser({ headless: true }), page = await browser.newPage({ viewport: { width: size, height: size } });
page.on('pageerror', e => console.log('PAGE', e.message)); page.on('console', m => { if (m.type() === 'error') console.log('CONSOLE', m.text().slice(0, 1500)); });
await page.goto('http://127.0.0.1:5389/', { waitUntil: 'load' }); await page.waitForFunction(() => window.bench, undefined, { timeout: 60000 });
for (const { file, ...q } of list) { const info = await page.evaluate(q => window.bench.show(q), q), to = resolve('out', file); if (!to.startsWith(resolve('out') + sep)) throw new Error('Capture must stay under out/'); mkdirSync(dirname(to), { recursive: true }); await page.screenshot({ path: to }); if (process.env.VERBOSE) console.log(file, JSON.stringify(info)); }
await browser.close();

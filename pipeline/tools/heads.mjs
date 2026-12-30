// node tools/heads.mjs <person>...   out/<person>/head.json for tools/from_model.py. Needs `npm run dev`.
import { mkdirSync, writeFileSync } from 'node:fs'; import { launchBrowser } from './browser.mjs';
const browser = await launchBrowser({ headless: true }), page = await browser.newPage({ viewport: { width: 1024, height: 1024 } }); page.on('pageerror', e => console.log('PAGE', e.message));
await page.goto('http://127.0.0.1:5389/', { waitUntil: 'load' }); await page.waitForFunction(() => window.bench, undefined, { timeout: 60000 });
for (const id of process.argv.slice(2)) { if (!/^[a-z0-9_-]+$/i.test(id)) throw new Error('Invalid id'); mkdirSync(`out/${id}`, { recursive: true }); writeFileSync(`out/${id}/head.json`, JSON.stringify(await page.evaluate(id => window.bench.head(id), id))); }
await browser.close();

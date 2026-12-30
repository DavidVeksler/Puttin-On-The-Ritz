import { readFileSync, readdirSync, statSync } from "node:fs";
import assert from "node:assert/strict";
const html = readFileSync("index.html", "utf8");
const title = html.match(/<title>(.+?)<\/title>/s)[1].trim();
const description = html.match(/name="description"\s+content="([^"]+)"/)[1];
assert(title.length > 0 && title.length <= 60);
assert(description.length >= 150 && description.length <= 200);
assert.match(
  html,
  /rel="canonical"\s+href="https:\/\/theritz\.davidveksler\.com\/"/,
);
JSON.parse(html.match(/application\/ld\+json">([\s\S]*?)<\/script>/)[1]);
for (const path of readdirSync("public", { recursive: true })) {
  const item = statSync("public/" + path);
  if (item.isFile()) assert(item.size <= 25 * 1024 ** 2, path);
}
for (const file of ["sitemap.xml", "llms.txt", "robots.txt"])
  assert(statSync("public/" + file).size);

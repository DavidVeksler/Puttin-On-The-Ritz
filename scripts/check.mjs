import { readFileSync, readdirSync, statSync } from "node:fs";
import assert from "node:assert/strict";
import { versionOf } from "./versions.mjs";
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
const json = (file) => JSON.parse(readFileSync(file, "utf8"));
const cast = json("assets/human-characters.json").characters;
const people = json("pipeline/people/people.json");
const baseline = json(
  "pipeline/baseline/assets/human-characters.json",
).characters;
for (const [id, entry] of Object.entries(cast)) {
  const actor = entry.actor || id;
  assert(entry.displayName?.trim(), id);
  assert.equal(entry.displayName, people[actor].displayName, id);
  if (baseline[id])
    assert.equal(entry.displayName, baseline[id].displayName, id);
}
const looks = Object.keys(json("assets/runway.json"));
assert.equal(
  new Set(looks.map((id) => cast[id].displayName)).size,
  looks.length,
);
for (const id of looks) {
  assert(statSync("public/cast/" + id + ".webp").size);
  assert(statSync("public/cast/full/" + id + ".avif").size);
  assert(statSync("public/models/humans/" + id + ".glb").size);
  const { actor, finish } = cast[id];
  for (const map of [
    finish.sheet,
    ...["color", "normal", "mask"].map((k) => finish.body + "-" + k),
    (actor || id) + "-face",
    (actor || id) + "-face-detail",
  ])
    assert(statSync("public/textures/humans/" + map + ".ktx2").size);
}
// These files are cached for a year under their versions, so the versions must match.
for (const [versions, folder, ending] of [
  ["human-model-versions", "models/humans/", ".glb"],
  ["human-texture-versions", "textures/humans/", ".ktx2"],
]) {
  const known = json("assets/" + versions + ".json");
  for (const file of readdirSync("public/" + folder))
    assert.equal(
      known[file.replace(ending, "")],
      versionOf("public/" + folder + file),
      file + " differs from assets/" + versions + ".json",
    );
}

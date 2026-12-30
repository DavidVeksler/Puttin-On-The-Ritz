// Prints a before/after table in Markdown from the results of run.mjs.
// node scripts/bench/table.mjs <folder> [before] [after] [profile]
import { existsSync, readFileSync } from "node:fs";
const [, , folder, a = "before", b = "after", profile = "desktop"] =
  process.argv;
const read = (label) => {
  const all = { launches: {}, phases: {}, memory: {} };
  for (const part of ["launch", "interact", "loop", "memory"]) {
    const file = `${folder}/${label}-${profile}-${part}.json`;
    if (!existsSync(file)) continue;
    const one = JSON.parse(readFileSync(file, "utf8"));
    for (const key of Object.keys(all)) Object.assign(all[key], one[key]);
    all.system ??= one.system;
  }
  return all;
};
const old = read(a),
  now = read(b);
const get = (from, path) => path.reduce((o, k) => o?.[k], from);
const show = (v) =>
  v == null ? "n/a" : v >= 10000 ? Math.round(v).toLocaleString("en") : v;
const row = (name, ...path) => {
  const [x, y] = [get(old, path), get(now, path)];
  if (x != null || y != null)
    console.log(`| ${name} | ${show(x)} | ${show(y)} |`);
};
console.log(JSON.stringify(now.system));
console.log(`\n| ${profile} | ${a} | ${b} |\n| --- | ---: | ---: |`);
for (const [net, title] of [
  ["local", "local"],
  ["4g", "9 Mbit/s, 85 ms"],
])
  for (const kind of ["cold", "warm"]) {
    const at = ["launches", net, kind];
    row(`${kind}, ${title}: stage visible, ms`, ...at, "firstFrameMs");
    row(`${kind}, ${title}: first person, ms`, ...at, "firstModelMs");
    row(`${kind}, ${title}: shader blocking, ms`, ...at, "shaderBlockingMs");
    // Over a local connection Chrome often reports no size.
    if (net !== "local")
      row(`${kind}, ${title}: MB received by then`, ...at, "MBToFirstModel");
  }
for (const phase of ["loop", "rapid", "orbit", "portrait", "paused"]) {
  const at = ["phases", phase];
  row(`${phase}: frames drawn a second`, ...at, "drawnFps");
  row(`${phase}: median frame, ms`, ...at, "frameMs", "median");
  row(`${phase}: p95 frame, ms`, ...at, "frameMs", "p95");
  row(`${phase}: longest frame, ms`, ...at, "frameMs", "max");
  row(`${phase}: frames over 50 ms`, ...at, "longFrames", "over50");
  row(`${phase}: long tasks, ms in all`, ...at, "longTasks", "ms");
  row(`${phase}: script time a frame, median ms`, ...at, "cpuMs", "median");
  row(`${phase}: GPU time a frame, median ms`, ...at, "gpuMs", "median");
  row(`${phase}: draw calls, median`, ...at, "drawCalls", "median");
  row(`${phase}: triangles, median`, ...at, "triangles", "median");
}
for (const when of ["realtimeLoop", "firstModel", "lap1", "lap2", "lap3"]) {
  const at = ["memory", when];
  row(`${when}: people loaded`, ...at, "people");
  row(`${when}: textures / Three.js`, ...at, "textures");
  row(`${when}: geometries / Three.js`, ...at, "geometries");
  row(`${when}: programs`, ...at, "programs");
  row(`${when}: texture MB`, ...at, "textureMB");
  row(`${when}: vertex and index MB`, ...at, "bufferMB");
  row(`${when}: array buffers MB`, ...at, "arrayBuffersMB");
  row(`${when}: JS heap MB`, ...at, "jsHeapMB");
  row(`${when}: renderer process MB`, ...at, "processPrivateMB", "renderer");
  row(`${when}: GPU process MB`, ...at, "processPrivateMB", "GPU");
}

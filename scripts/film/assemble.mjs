// Joins the rendered scenes, lays the titles over them and adds the whole song.
// Usage: node scripts/film/assemble.mjs <work folder> <song.wav> <film.mp4> [film.json]
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [work, song, out, plan] = process.argv.slice(2);
const film = JSON.parse(
  readFileSync(plan ?? new URL("film.json", import.meta.url), "utf8"),
);
const { fps } = film,
  total = film.shots.reduce((sum, shot) => sum + shot.seconds, 0);
// LEAD in src/film.js and beat in src/show.js.
const LEAD = 13,
  BEAT = 7.7;
const titles = [
  ["opening", 0.9, 6.6, 0.9],
  ["top", 8.5, 133.5, 0.8],
  ...Array.from({ length: 16 }, (_, i) => {
    const front = LEAD + i * BEAT;
    return [
      "look-" + String(i + 1).padStart(2, "0"),
      front - 1.7,
      front + 3.6,
      0.45,
    ];
  }),
  ["closing", 138, total, 1],
];
const list = join(work, "scenes.txt");
writeFileSync(
  list,
  film.shots
    .map(
      ({ id }) =>
        `file '${work.replaceAll("\\", "/")}/${film.name}/scenes/${id}/${id}.mp4'`,
    )
    .join("\n"),
);
const inputs = ["-f", "concat", "-safe", "0", "-i", list, "-i", song],
  graph = [`[0:v]setpts=N/${fps}/TB,format=yuv420p10[v0]`];
titles.forEach(([name, from, to, fade], i) => {
  const length = to - from;
  inputs.push(
    "-loop",
    "1",
    "-framerate",
    String(fps),
    "-t",
    String(length),
    "-i",
    join(work, "titles", name + ".png"),
  );
  const last =
    name === "closing"
      ? ""
      : `,fade=t=out:st=${length - fade}:d=${fade}:alpha=1`;
  graph.push(
    `[${i + 2}:v]scale=${film.width}:${film.height},format=rgba,fade=t=in:d=${fade}:alpha=1${last},setpts=PTS+${from}/TB[t${i}]`,
    `[v${i}][t${i}]overlay=format=yuv420p10:eof_action=pass[v${i + 1}]`,
  );
});
graph.push(
  `[v${titles.length}]fade=t=in:d=0.8,fade=t=out:st=${total - 1.3}:d=1.3[v]`,
  `[1:a]apad,atrim=end=${total}[a]`,
);
execFileSync(
  "ffmpeg",
  // prettier-ignore
  ["-v", "error", "-stats", "-nostdin", "-y", ...inputs, "-filter_complex", graph.join(";"), "-map", "[v]", "-map", "[a]",
    "-frames:v", String(total * fps), "-r", String(fps), "-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", "17", "-b:v", "0",
    "-profile:v", "main10", "-pix_fmt", "p010le", "-spatial-aq", "1", "-g", String(fps * 2), "-color_range", "tv", "-colorspace", "bt709",
    "-color_primaries", "bt709", "-color_trc", "bt709", "-tag:v", "hvc1", "-c:a", "aac", "-b:a", "320k", "-movflags", "+faststart", out],
  { stdio: "inherit" },
);

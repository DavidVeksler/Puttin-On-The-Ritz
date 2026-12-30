// Sheets of close-ups: node scripts/inspect/portraits.mjs <folder> [id ...] writes one sheet for each light, a row for each person: front, three-quarter, profile, the show's own frame. Needs FFmpeg.
import { execFileSync } from "node:child_process";
import { mkdirSync } from "node:fs";
import { openBench } from "./open.mjs";
import wardrobe from "../../assets/runway.json" with { type: "json" };
const [out, ...chosen] = process.argv.slice(2),
  ids = chosen.length ? chosen : Object.keys(wardrobe),
  shots = [
    { angle: 0, away: 0.62 },
    { angle: 42, away: 0.62 },
    { angle: 88, away: 0.62 },
    {},
  ];
mkdirSync(out, { recursive: true });
await Promise.all(
  ["studio", "night"].map(async (light) => {
    const bench = await openBench({
        page: "faces",
        models: process.env.MODELS,
      }),
      names = [];
    for (const id of ids)
      for (const [k, shot] of shots.entries()) {
        const name = `${out}/${id}-${light}-${k}.png`;
        await bench.shoot({ id, light, ...shot }, name);
        names.push(name);
      }
    if (bench.said.length) console.log(light, [...new Set(bench.said)]);
    await bench.close();
    // Six people to a sheet: more would be scaled down past judging.
    for (let s = 0; s * 24 < names.length; s++) {
      const part = names.slice(s * 24, s * 24 + 24);
      execFileSync("ffmpeg", [
        ...["-v", "error", "-y"],
        ...part.flatMap((n) => ["-i", n]),
        "-filter_complex",
        part.map((_, i) => `[${i}]scale=480:-1[s${i}]`).join(";") +
          ";" +
          part.map((_, i) => `[s${i}]`).join("") +
          `xstack=inputs=${part.length}:layout=${part.map((_, i) => `${(i % 8) * 480}_${Math.floor(i / 8) * 480}`).join("|")}`,
        ...["-frames:v", "1", `${out}/${light}-${s}.png`],
      ]);
    }
  }),
);

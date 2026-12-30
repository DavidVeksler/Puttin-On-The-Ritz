// Use the UI-free middle of each mobile close-up from scripts/test.mjs.
import { execFileSync } from "node:child_process";
import { mkdirSync } from "node:fs";
import wardrobe from "../assets/runway.json" with { type: "json" };
import spec from "../assets/human-characters.json" with { type: "json" };
mkdirSync("public/cast", { recursive: true });
for (const id of Object.keys(wardrobe)) {
  const name = spec.characters[id].displayName;
  execFileSync("ffmpeg", [
    "-v",
    "error",
    "-y",
    "-i",
    "work/" + name + ".png",
    "-vf",
    "crop=390:430:0:125,scale=180:-1:flags=lanczos",
    "-c:v",
    "libwebp",
    "-lossless",
    "1",
    "public/cast/" + id + ".webp",
  ]);
}

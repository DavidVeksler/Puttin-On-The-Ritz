// Writes the content versions of the models: node scripts/versions.mjs
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
export const versionOf = (file) =>
  createHash("sha256").update(readFileSync(file)).digest("hex").slice(0, 10);
if (process.argv[1]?.endsWith("versions.mjs")) {
  const versions = Object.fromEntries(
    readdirSync("public/models/humans")
      .sort()
      .map((f) => [
        f.replace(".glb", ""),
        versionOf("public/models/humans/" + f),
      ]),
  );
  writeFileSync(
    "assets/human-model-versions.json",
    JSON.stringify(versions, null, 1) + "\n",
  );
}

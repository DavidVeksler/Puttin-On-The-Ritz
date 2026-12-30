// Takes the same poses from two builds and joins them: old on the left, new on the right.
// node scripts/bench/pairs.mjs <old dist> <new dist> [work/pairs] [looks, e.g. 0,3,11]
import { chromium } from "playwright";
import { execFileSync } from "node:child_process";
import { mkdirSync } from "node:fs";
import { serve } from "./serve.mjs";

const [, , before, after, out = "work/pairs", looks = "0,3,11"] = process.argv;
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ channel: "chrome" });
const DEVICES = {
  desktop: { viewport: { width: 1600, height: 900 } },
  phone: { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 },
};
// Seconds after the front mark's cue. "Next" always lands on 1.24.
const POSES = { face: 1.24, turn: 3.2, leaving: 5.4, full: 7.7 - 1.2 };
async function shoot(build, dist, device) {
  const site = await serve(dist);
  const page = await browser.newPage(DEVICES[device]);
  await page.addInitScript({ path: "scripts/bench/probe.js" });
  await page.goto(site.url);
  await page.waitForSelector("body[data-ready]", { timeout: 120000 });
  await page.evaluate(() => (__probe.warp = 0));
  const settled = () =>
    page.waitForFunction(
      () =>
        __probe.skip <= 0 &&
        document.body.dataset.loaded === "true" &&
        __probe.three.scene.children.filter((c) => c.name.startsWith("Human /"))
          .length >= 6,
      null,
      { timeout: 120000 },
    );
  let at = 0;
  for (const look of looks.split(",").map(Number)) {
    // "Next" then "previous" also resets the clock for the look on show.
    const steps =
      look === at ? ["next", "prev"] : Array(look - at).fill("next");
    for (const id of steps)
      await page.evaluate((id) => document.getElementById(id).click(), id);
    at = look;
    // Let the six looks around this one arrive before the picture.
    await page.waitForTimeout(4500);
    let clock = 1.24;
    for (const [pose, seconds] of Object.entries(POSES)) {
      await page.evaluate(
        (ms) => (__probe.skip = ms),
        (seconds - clock) * 1000,
      );
      clock = seconds;
      await settled();
      await page.waitForTimeout(400);
      await page.screenshot({
        path: `${out}/${build}-${device}-${look}-${pose}.png`,
      });
    }
    if (clock > 3.85) at++;
  }
  await page.close();
  site.close();
}
await Promise.all(
  Object.keys(DEVICES).flatMap((device) => [
    shoot("old", before, device),
    shoot("new", after, device),
  ]),
);
await browser.close();
for (const device of Object.keys(DEVICES))
  for (const look of looks.split(","))
    for (const pose of Object.keys(POSES)) {
      const name = `${device}-${look}-${pose}.png`;
      execFileSync("ffmpeg", ["-v", "error", "-y", "-i", `${out}/old-${name}`, "-i", `${out}/new-${name}`, "-filter_complex", "hstack", `${out}/${name}`]); // prettier-ignore
    }
console.log("wrote", out);

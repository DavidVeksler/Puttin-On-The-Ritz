// Presses a production build harder than a visitor does and checks what is on stage.
// node scripts/stress.mjs [dist]
import { chromium } from "playwright";
import assert from "node:assert/strict";
import { serve } from "./bench/serve.mjs";
const site = await serve(process.argv[2] || "dist");
const browser = await chromium.launch({
  channel: "chrome",
  args: ["--enable-unsafe-swiftshader"],
});
const phone = { width: 390, height: 844 };
async function show(options, prepare) {
  const page = await browser.newPage(options);
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  await page.addInitScript({ path: "scripts/bench/probe.js" });
  await prepare?.(page);
  await page.goto(site.url);
  await page.waitForSelector("body[data-ready]", { timeout: 30000 });
  return { page, errors };
}
const loaded = (page) =>
  page.waitForSelector("body[data-loaded=true]", { timeout: 30000 });
const people = (page) =>
  page.evaluate(() =>
    __probe.three.scene.children
      .filter((c) => c.name.startsWith("Human /"))
      .map((c) => [c.name.slice(8), c.visible]),
  );
const frames = (page, ms) =>
  page.evaluate(async (ms) => {
    const drawn = () => __probe.frames.filter((f) => f[4]).length;
    const before = drawn();
    await new Promise((done) => setTimeout(done, ms));
    return drawn() - before;
  }, ms);

const cases = {
  // One lap on a fast clock. Everybody the blocking puts on stage must be there.
  async lap() {
    const { page, errors } = await show({
      viewport: { width: 640, height: 400 },
    });
    await page.waitForFunction(
      () =>
        __probe.three.scene.children.filter((c) => c.name.startsWith("Human /"))
          .length >= 6,
      null,
      { timeout: 30000 },
    );
    await page.evaluate(() => {
      window.stage = {
        least: 9,
        most: 0,
        seen: new Set(),
        changes: 0,
        cuts: [],
      };
      let there = new Map();
      __probe.warp = 4;
      let look;
      const watch = () => {
        const all = __probe.three.scene.children.filter((c) =>
          c.name.startsWith("Human /"),
        );
        const on = all.filter((c) => c.visible);
        const now = document.getElementById("look").textContent;
        if (look && now !== look) stage.changes++;
        look = now;
        stage.least = Math.min(stage.least, on.length);
        stage.most = Math.max(stage.most, all.length);
        for (const c of on) stage.seen.add(c.name);
        // People come and go behind the wings, never in view.
        const here = new Map(on.map((c) => [c.name, c.position.x]));
        for (const [a, b, what] of [
          [there, here, "left"],
          [here, there, "came"],
        ])
          for (const [name, x] of a)
            if (there.size && !b.has(name) && Math.abs(x) < 8)
              stage.cuts.push([what, name, x]);
        there = here;
        requestAnimationFrame(watch);
      };
      requestAnimationFrame(watch);
    });
    await page.waitForFunction(() => stage.changes >= 17, null, {
      timeout: 90000,
    });
    const stage = await page.evaluate(() => ({
      ...window.stage,
      seen: window.stage.seen.size,
      blank: __probe.blank,
    }));
    // Entry and exit take about 17 s each side of a 7.7 s beat.
    assert(stage.least >= 3, JSON.stringify(stage));
    assert.equal(stage.seen, 16);
    assert.equal(stage.blank, 0);
    assert.deepEqual(stage.cuts, []);
    assert(stage.most <= 9, JSON.stringify(stage));
    assert.deepEqual(errors, []);
    return stage;
  },
  async rapid() {
    const { page, errors } = await show({ viewport: phone, hasTouch: true });
    for (let i = 0; i < 40; i++)
      await page.evaluate(
        (id) => document.getElementById(id).click(),
        i % 7 > 4 ? "prev" : "next",
      );
    for (let i = 0; i < 24; i++) {
      await page.evaluate(
        (id) => document.getElementById(id).click(),
        i % 5 === 4 ? "prev" : i % 9 === 8 ? "portrait" : "next",
      );
      await page.waitForTimeout(70);
    }
    await loaded(page);
    await page.waitForTimeout(6000);
    const on = await people(page);
    assert(on.length <= 7, String(on));
    assert(on.some(([, visible]) => visible));
    // Shared maps survive those who leave: nothing on stage uses a disposed one.
    const missing = await page.evaluate(() => {
      const { scene, renderer } = __probe.three,
        lost = [];
      for (const c of scene.children)
        if (c.name.startsWith("Human /"))
          c.traverse((m) => {
            for (const u of Object.values(m.material?.userData.uniforms || {}))
              if (
                u.value?.isTexture &&
                !renderer.properties.get(u.value).__webglTexture
              )
                lost.push(m.name);
          });
      return lost;
    });
    assert.deepEqual(missing, []);
    assert.deepEqual(errors, []);
    return on.length;
  },
  // A still picture is not drawn again until something changes.
  async paused() {
    const { page, errors } = await show({
      viewport: { width: 900, height: 600 },
    });
    await page.click("#play");
    await page.waitForTimeout(5000);
    const still = await frames(page, 1500);
    await page.mouse.move(450, 200);
    await page.mouse.down();
    await page.mouse.move(520, 220, { steps: 5 });
    await page.mouse.up();
    const orbit = await frames(page, 300);
    await page.waitForTimeout(3000);
    const rest = await frames(page, 1000);
    await page.setViewportSize({ width: 700, height: 500 });
    const resized = await frames(page, 500);
    await page.click("#play");
    const playing = await frames(page, 1000);
    assert.equal(still, 0);
    assert(orbit > 3, "orbit " + orbit);
    assert.equal(rest, 0);
    assert(resized >= 1, "resize");
    assert(playing > 10, "playing " + playing);
    assert.deepEqual(errors, []);
    return { still, orbit, rest, resized, playing };
  },
  // Turning a phone must not widen its page.
  async turn() {
    const { page, errors } = await show({
      viewport: phone,
      deviceScaleFactor: 2,
      isMobile: true,
      hasTouch: true,
    });
    for (const [width, height] of [
      [844, 390],
      [390, 844],
    ]) {
      await page.setViewportSize({ width, height });
      // A busy machine may need a moment for the next frame, but it has to come.
      await page.waitForFunction(
        (turned) => {
          const c = document.querySelector("canvas");
          return Math.abs(c.width / c.height / turned - 1) < 0.01;
        },
        width / height,
        { timeout: 8000 },
      );
      const [page_, canvas, ratio] = await page.evaluate(() => {
        const c = document.querySelector("canvas");
        return [
          document.documentElement.scrollWidth,
          c.clientWidth,
          c.width / c.height,
        ];
      });
      assert.equal(page_, width);
      assert.equal(canvas, width);
      assert(
        Math.abs(ratio / (width / height) - 1) < 0.01,
        [ratio, width / height].join(),
      );
    }
    assert.deepEqual(errors, []);
  },
  // A phone may drop the graphics context of a background tab. The show starts over.
  async context() {
    const { page, errors } = await show({
      viewport: { width: 640, height: 400 },
    });
    const again = page.waitForEvent("load", { timeout: 30000 });
    await page.evaluate(() => {
      const gl = document.querySelector("canvas").getContext("webgl2");
      const lose = gl.getExtension("WEBGL_lose_context");
      lose.loseContext();
      setTimeout(() => lose.restoreContext(), 500);
    });
    await again;
    await page.waitForSelector("body[data-ready]", { timeout: 30000 });
    await page.waitForFunction(() => __probe.firstModel > 0);
    // Nothing may be drawn from data that is gone.
    assert.deepEqual(errors, []);
  },
  // The stage opens before the first person, one failed file is asked for again.
  async slow() {
    let failed = 0;
    const { page, errors } = await show(
      { viewport: { width: 640, height: 400 } },
      async (page) => {
        const cdp = await page.context().newCDPSession(page);
        await cdp.send("Network.enable");
        await cdp.send("Network.emulateNetworkConditions", {
          offline: false,
          latency: 150,
          downloadThroughput: 2.5e6,
          uploadThroughput: 1e6,
        });
        await page.route("**/imogen.glb*", (route) =>
          failed++ ? route.continue() : route.abort(),
        );
      },
    );
    const times = await page.evaluate(() => [
      __probe.firstFrame,
      __probe.firstModel,
    ]);
    assert(times[0] < times[1]);
    assert(failed >= 2);
    assert(
      errors.every((e) => /ERR_FAILED/.test(e)),
      String(errors),
    );
    return times.map(Math.round);
  },
};
const wanted = process.argv.slice(3);
const outcomes = await Promise.allSettled(
  Object.entries(cases)
    .filter(([name]) => !wanted.length || wanted.includes(name))
    .map(async ([name, run]) => {
      try {
        console.log("ok", name, JSON.stringify((await run()) ?? ""));
      } catch (error) {
        console.error("FAILED", name, error);
        throw error;
      }
    }),
);
await browser.close();
site.close();
process.exitCode = outcomes.some((o) => o.status === "rejected") ? 1 : 0;

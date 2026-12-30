import wardrobe from "../assets/runway.json" with { type: "json" };
import spec from "../assets/human-characters.json" with { type: "json" };
import { chromium } from "playwright";
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { mkdir } from "node:fs/promises";
await mkdir("work", { recursive: true });
const browser = await chromium.launch({
  channel: "chrome",
  args: [
    "--enable-unsafe-swiftshader",
    "--autoplay-policy=document-user-activation-required",
    ...(process.env.RITZ_EDGE_IP
      ? [
          `--host-resolver-rules=MAP theritz.davidveksler.com ${process.env.RITZ_EDGE_IP}`,
        ]
      : []),
  ],
});
try {
  const page = await browser.newPage({
    viewport: { width: 1360, height: 820 },
  });
  const errors = [];
  page.on("console", (m) => {
    if (m.type() === "error") {
      console.error(m.text().slice(0, 1500));
      errors.push(m.text());
    }
  });
  page.on("pageerror", (e) => {
    errors.push(e);
    console.error(e);
  });
  page.on("response", (r) => {
    if (r.status() >= 400) console.error(r.status(), r.url());
  });
  await page.goto(process.argv[2] || "http://127.0.0.1:5392/");
  const hasAudio = process.argv[2] || existsSync("public/puttin-on-the-ritz.mp3");
  const paused = () => page.$eval("audio", (a) => a.paused);
  assert.equal(await paused(), true);
  await page.locator("#play[aria-label=Pause]").click();
  if (hasAudio) {
    // The first gesture anywhere starts the music.
    await page.waitForFunction(
      () => document.querySelector("audio").currentTime > 0,
    );
    assert.equal(await page.locator("#sound span").textContent(), "Sound on");
    await page.click("#sound");
    assert.equal(await paused(), true);
  }
  await page.waitForSelector("body[data-ready]", { timeout: 180000 });
  const shot = async (s) => {
    await page.waitForTimeout(550);
    await page.screenshot({ path: "work/" + s + ".png" });
  };
  await shot("front");
  await page.click("#cast");
  assert.equal(
    await page.locator("#grid button").count(),
    Object.keys(wardrobe).length,
  );
  await page.waitForFunction(() =>
    Array.from(document.querySelectorAll("#grid .face")).every(
      (img) => img.naturalWidth > 0,
    ),
  );
  await shot("grid");
  await page.click("#full-body");
  await page.waitForFunction(() =>
    Array.from(document.querySelectorAll("#grid .body")).every(
      (img) => img.complete && img.naturalWidth > 0,
    ),
  );
  assert.equal(await page.locator("#grid .face:visible").count(), 0);
  await shot("grid-full");
  await page.click("#full-body");
  assert.equal(await page.locator("#grid .body:visible").count(), 0);
  await page.keyboard.press("Escape");
  assert.equal(await page.locator("#name").textContent(), "Imogen");
  await page.click("#portrait");
  await shot("portrait");
  await page.click("#next");
  await page.waitForSelector('#name:text("Facundo")');
  await shot("second");
  await page.click("#prev");
  await page.click("#reset");
  await page.setViewportSize({ width: 390, height: 844 });
  await shot("mobile");
  await page.click("#cast");
  await shot("grid-mobile");
  await page.click("#full-body");
  await shot("grid-full-mobile");
  await page.click("#full-body");
  await page.locator("#grid button").last().click();
  await page.waitForSelector('#name:text("Freya")');
  await page.waitForSelector("body[data-loaded=true]");
  await page.click("#cast");
  assert.equal(
    await page.locator("#grid [aria-current=true] span").textContent(),
    "Freya",
  );
  await page.locator("#grid button").first().click();
  await page.waitForSelector('#name:text("Imogen")');
  await page.click("#reset");
  const cast = Object.keys(wardrobe).map(
    (id) => spec.characters[id].displayName,
  );
  for (const name of [...cast.slice(1), cast[0]]) {
    await page.click("#next");
    await page.waitForSelector('#name:text("' + name + '")');
    await page.waitForSelector("body[data-loaded=true]");
    assert.equal(
      await page.locator("#look").textContent(),
      "Look " +
        String(cast.indexOf(name) + 1).padStart(2, "0") +
        " / " +
        cast.length,
    );
    await shot(name);
  }
  await page.mouse.move(155, 350);
  await page.mouse.down();
  await page.mouse.move(265, 395, { steps: 6 });
  await page.mouse.up();
  await shot("orbit");
  await page.click("#reset");
  if (hasAudio) {
    // A visitor's mute survives later gestures.
    assert.equal(await paused(), true);
    await page.click("#sound");
    assert.equal(await paused(), false);
    await page.waitForFunction(
      () => document.querySelector("audio").currentTime > 0,
    );
    await page.click("#sound");
  }
  await page.click("#play");
  await page.waitForSelector('#name:text("Facundo")');
  await shot("walk");
  await page.waitForFunction(
    () =>
      document.querySelector("#line").style.transform.includes("scaleX") &&
      parseFloat(document.querySelector("#line").style.transform.slice(7)) >
        0.68,
  );
  await shot("arrival");
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}

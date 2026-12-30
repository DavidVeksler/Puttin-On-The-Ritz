import { chromium } from "playwright";
import assert from "node:assert/strict";
import { mkdir } from "node:fs/promises";
await mkdir("work", { recursive: true });
const browser = await chromium.launch({
  channel: "chrome",
  args: [
    "--enable-unsafe-swiftshader",
    ...(process.env.RITZ_EDGE_IP
      ? [`--host-resolver-rules=MAP theritz.davidveksler.com ${process.env.RITZ_EDGE_IP}`]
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
  await page.locator("#play[aria-label=Pause]").click();
  await page.waitForSelector("body[data-ready]", { timeout: 90000 });
  const shot = async (s) => {
    await page.waitForTimeout(550);
    await page.screenshot({ path: "work/" + s + ".png" });
  };
  await shot("front");
  await page.click("#portrait");
  await shot("portrait");
  await page.click("#next");
  await page.waitForSelector('#name:text("Facundo")');
  await shot("second");
  await page.click("#prev");
  await page.click("#reset");
  await page.setViewportSize({ width: 390, height: 844 });
  await shot("mobile");
  for (const name of [
    "Facundo",
    "Xiu",
    "Daichi",
    "Hiwot",
    "Jiho",
    "Vasilisa",
    "Imogen",
  ]) {
    await page.click("#next");
    await page.waitForSelector('#name:text("' + name + '")');
    await shot(name);
  }
  await page.mouse.move(155, 350);
  await page.mouse.down();
  await page.mouse.move(265, 395, { steps: 6 });
  await page.mouse.up();
  await shot("orbit");
  await page.click("#reset");
  if (
    process.argv[2] ||
    (await import("node:fs")).existsSync("public/live-room.mp3")
  ) {
    await page.click("#sound");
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

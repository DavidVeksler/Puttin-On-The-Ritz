// Photograph every look at full length for the Cast grid. Run it with the dev server open.
import { execFileSync } from "node:child_process";
import { mkdirSync } from "node:fs";
import { chromium } from "playwright";
import wardrobe from "../assets/runway.json" with { type: "json" };
mkdirSync("public/cast/full", { recursive: true });
mkdirSync("work/full", { recursive: true });
const browser = await chromium.launch({
  channel: "chrome",
  args: ["--enable-unsafe-swiftshader"],
});
try {
  const page = await browser.newPage({
    viewport: { width: 368, height: 800 },
    deviceScaleFactor: 1.65,
  });
  await page.goto(process.argv[2] || "http://127.0.0.1:5392/");
  await page.waitForSelector("body[data-ready]", { timeout: 180000 });
  await page.addStyleTag({
    content: "header, footer, #line, #status { display: none !important }",
  });
  for (const [i, id] of Object.keys(wardrobe).entries()) {
    await page.evaluate((i) => window.fullLength(i), i);
    await page.waitForFunction(
      (n) => document.getElementById("look").textContent.startsWith(n),
      "Look " + String(i + 1).padStart(2, "0"),
    );
    await page.waitForSelector("body[data-loaded=true]", { state: "attached" });
    // Neighbours still loading would leave some pictures with an empty runway.
    await page.waitForLoadState("networkidle");
    await page.waitForTimeout(1500);
    // The crop ends the picture at the edge of the deck.
    const png = "work/full/" + id + ".png";
    await page.screenshot({ path: png });
    execFileSync("ffmpeg", [
      ...["-v", "error", "-y", "-i", png],
      ...[
        "-vf",
        "crop=iw:ih*0.91:0:0,scale=368:728:flags=lanczos",
        "-frames:v",
        "1",
      ],
      ...["-c:v", "libaom-av1", "-still-picture", "1", "-crf", "24"],
      ...["-cpu-used", "4", "-pix_fmt", "yuv420p10le"],
      "public/cast/full/" + id + ".avif",
    ]);
  }
} finally {
  await browser.close();
}

// Opens the clothing bench on a dev server of its own, so another agent's server and port are left alone.
import { chromium } from "playwright";
import { basename, join } from "node:path";
import { createServer } from "vite";
// Benches of one process share a server: two would fight over the cache of prepared modules.
let serving,
  open = 0;
async function serve() {
  const server = await createServer({
    server: { host: "127.0.0.1", port: 0, hmr: false, watch: null },
    // The show may be open on another server of this checkout.
    cacheDir: "node_modules/.vite-inspect",
    logLevel: "error",
  });
  await server.listen();
  return server;
}
export async function openBench({
  page: name = "index",
  flat = false,
  models,
} = {}) {
  const server = await (serving ??= serve());
  open++;
  const { port } = server.httpServer.address();
  const browser = await chromium.launch({
    channel: "chrome",
    args: ["--use-angle=d3d11", "--enable-unsafe-swiftshader"],
  });
  const page = await browser.newPage({
    viewport: { width: 1400, height: 1400 },
  });
  const said = [];
  page.on("pageerror", (e) => said.push(String(e)));
  page.on(
    "console",
    (m) => /error|warning/.test(m.type()) && said.push(m.text().slice(0, 600)),
  );
  // Another folder of models, for a comparison with an earlier build.
  let served = 0;
  if (models)
    await page.route(/\/models\/humans\/[^/?]+\.glb(\?|$)/, (route) => {
      served++;
      return route.fulfill({
        path: join(models, basename(new URL(route.request().url()).pathname)),
      });
    });
  await page.goto(
    `http://127.0.0.1:${port}/scripts/inspect/${name}.html${flat ? "?flat" : ""}`,
  );
  await page.waitForFunction(() => window.bench, undefined, {
    timeout: 60000,
  });
  return {
    page,
    said,
    shoot: async (o, path) => {
      const at = await page.evaluate((o) => bench.shoot(o), o);
      if (path) await page.locator("canvas").screenshot({ path });
      return at;
    },
    close: async () => {
      await browser.close();
      if (!--open) {
        serving = undefined;
        await server.close();
      }
      // A comparison that quietly drew the show's own models would prove nothing.
      if (models && !served) throw Error("No model came from " + models);
    },
  };
}

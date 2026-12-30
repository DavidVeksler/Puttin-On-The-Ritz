// Draws the film's titles as transparent pictures from the built page, so they use the
// site's own type and layout. Usage: node scripts/film/titles.mjs <built site> <out folder>
import { mkdirSync } from "node:fs";
import { chromium } from "playwright";
import { createReadStream, existsSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join } from "node:path";

const [site, out] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const types = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".css": "text/css",
  ".svg": "image/svg+xml",
};
const server = createServer((request, response) => {
  const path = new URL(request.url, "http://x").pathname,
    file = join(site, path === "/" ? "index.html" : path);
  // The show itself is not needed.
  if (extname(file) === ".js" || !existsSync(file))
    return response.writeHead(404).end();
  response.writeHead(200, {
    "content-type": types[extname(file)] ?? "application/octet-stream",
  });
  createReadStream(file).pipe(response);
}).listen(0, "127.0.0.1");
await new Promise((done) => server.once("listening", done));

const { default: looks } = await import("../../assets/runway.json", {
  with: { type: "json" },
});
const { default: spec } = await import("../../assets/human-characters.json", {
  with: { type: "json" },
});
const cast = Object.entries(looks).map(([id, outfit]) => [
  spec.characters[id].displayName,
  outfit,
]);

const browser = await chromium.launch({ channel: "chrome" });
const page = await browser.newPage({
  viewport: { width: 1280, height: 720 },
  deviceScaleFactor: 2,
});
await page.goto(`http://127.0.0.1:${server.address().port}/`);
await page.addStyleTag({
  content: `body{background:none}canvas,nav,.transport,.views,#line,#status{display:none!important}
  #card{position:fixed;inset:0;display:none;flex-direction:column;align-items:center;justify-content:center;text-align:center;text-shadow:0 2px 14px #000,0 0 40px #000}
  #card h2{font-size:76px;line-height:1.15;margin:14px 0 12px}#card small{font-size:17px;margin:3px 0}
  #card p{margin:8px 0 0;font-size:21px;letter-spacing:.04em}
  .opening #card,.closing #card{display:flex}.opening header,.opening footer,.closing footer,.closing header{display:none}
  .opening #card{background:radial-gradient(#030714b0,#03071440 65%,transparent)}
  .closing #card{background:#030714a8}.closing #card h2{font-size:56px}
  .top footer,.look header{visibility:hidden}`,
});
await page.evaluate(() => {
  document.body.insertAdjacentHTML("beforeend", '<div id="card"></div>');
  return Promise.all([...document.fonts].map((f) => f.load()));
});
const shoot = async (name, state, card) => {
  await page.evaluate(
    ([s, c]) => {
      document.body.className = s;
      document.getElementById("card").innerHTML = c ?? "";
    },
    [state, card],
  );
  await page.evaluate(() =>
    Promise.all([...document.images].map((i) => i.decode().catch(() => {}))),
  );
  await page.screenshot({
    path: join(out, `${name}.png`),
    omitBackground: true,
  });
};
await shoot(
  "opening",
  "opening",
  '<img src="/fan.svg" width="92"><h2>Puttin’ On the Ritz</h2><small>Concordia Runway · Sixteen looks</small>',
);
await shoot("top", "top");
for (const [i, [name, outfit]] of cast.entries()) {
  await page.evaluate(
    ([n, o, l]) => {
      document.getElementById("name").textContent = n;
      document.getElementById("outfit").textContent = o;
      document.getElementById("look").textContent = l;
    },
    [name, outfit, `Look ${String(i + 1).padStart(2, "0")} / ${cast.length}`],
  );
  await shoot(`look-${String(i + 1).padStart(2, "0")}`, "look");
}
await shoot(
  "closing",
  "closing",
  '<img src="/fan.svg" width="70"><small>Rendered live in your browser</small><h2>theritz.davidveksler.com</h2><p>Pause, orbit and zoom in on every look</p><p style="font-size:15px;margin-top:34px;color:#e5ded2">Scene and character pipeline by David Veksler · Music: Irving Berlin, 1929, newly recorded<br>Orion Nebula: NASA, STScI, Caltech/IPAC</p>',
);
await browser.close();
server.close();
console.log(`${cast.length + 3} titles in ${out}`);

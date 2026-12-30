// Measures a production build. See docs/performance.md.
// node scripts/bench/run.mjs --dist dist --label after --profile desktop --only launch
// Sections: launch, interact, loop (one lap in real time), memory (three laps on a
// four times faster show clock). Timed sections must run one at a time.
import { chromium } from "playwright";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { cpus, release, tmpdir, totalmem } from "node:os";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { serve } from "./serve.mjs";

const { values: o } = parseArgs({
  options: {
    dist: { type: "string", default: "dist" },
    label: { type: "string", default: "run" },
    profile: { type: "string", default: "desktop" },
    only: { type: "string", default: "launch,interact,loop,memory" },
    networks: { type: "string", default: "local,4g" },
    launches: { type: "string", default: "3" },
    out: { type: "string", default: "work/bench" },
    // Extra Chrome switches, separated by spaces, for example to choose an adapter.
    chrome: { type: "string", default: "" },
  },
});
const PROFILES = {
  desktop: { viewport: { width: 1920, height: 1080 }, dpr: 1, cpu: 1 },
  // Emulation: phone viewport, touch and CPU throttling on the desktop GPU.
  phone: {
    viewport: { width: 390, height: 844 },
    dpr: 3,
    cpu: 4,
    touch: true,
  },
  // No GPU at all. Useful as a lower bound and for machines without one.
  software: {
    viewport: { width: 390, height: 844 },
    dpr: 1,
    cpu: 1,
    touch: true,
    swiftshader: true,
  },
};
// Megabits per second and round trip in ms.
const NETWORKS = { local: null, cable: [50, 20], "4g": [9, 85] };
const profile = PROFILES[o.profile];
const LOOK_S = 7.7,
  LOOP_S = LOOK_S * 16,
  WARP = 4,
  sections = o.only.split(",");

const site = await serve(o.dist);
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const round = (n, d = 1) => (n == null ? null : Number(n.toFixed(d)));
const MB = (n) => round(n / 1e6);
const quantile = (list, q) => {
  const s = [...list].sort((a, b) => a - b);
  return s.length ? s[Math.min(s.length - 1, Math.floor(q * s.length))] : null;
};

async function open(directory, network) {
  const context = await chromium.launchPersistentContext(directory, {
    channel: "chrome",
    headless: true,
    viewport: profile.viewport,
    deviceScaleFactor: profile.dpr,
    hasTouch: !!profile.touch,
    args: [
      ...(profile.swiftshader
        ? ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
        : ["--ignore-gpu-blocklist"]),
      // Looking for a proxy can delay the first request by seconds.
      "--no-proxy-server",
      ...o.chrome.split(" ").filter(Boolean),
    ],
  });
  const page = context.pages()[0] || (await context.newPage());
  await page.addInitScript({
    path: new URL("probe.js", import.meta.url).pathname.replace(
      /^\/(\w:)/,
      "$1",
    ),
  });
  const cdp = await context.newCDPSession(page);
  const net = { bytes: 0, requests: 0, notModified: 0, errors: [] };
  await cdp.send("Network.enable");
  cdp.on("Network.loadingFinished", (e) => {
    net.bytes += e.encodedDataLength;
    net.requests++;
  });
  cdp.on("Network.responseReceived", (e) => {
    if (e.response.status === 304) net.notModified++;
  });
  page.on("pageerror", (e) => net.errors.push(String(e)));
  page.on(
    "console",
    (m) => m.type() === "error" && net.errors.push(m.text().slice(0, 400)),
  );
  if (NETWORKS[network]) {
    const [mbps, latency] = NETWORKS[network];
    await cdp.send("Network.emulateNetworkConditions", {
      offline: false,
      latency,
      downloadThroughput: (mbps * 1e6) / 8,
      uploadThroughput: (mbps * 1e6) / 8,
    });
  }
  if (profile.cpu > 1)
    await cdp.send("Emulation.setCPUThrottlingRate", { rate: profile.cpu });
  return { context, page, cdp, net };
}

const mark = (page) =>
  page.evaluate(() => ({
    frame: __probe.frames.length,
    task: __probe.longTasks.length,
    waiting: __probe.waiting,
    blank: __probe.blank,
    at: performance.now(),
  }));
async function since(page, from) {
  const raw = await page.evaluate((m) => {
    const p = __probe;
    return {
      frames: p.frames.slice(m.frame + 1),
      tasks: p.longTasks.slice(m.task),
      waiting: p.waiting - m.waiting,
      blank: p.blank - m.blank,
      at: performance.now(),
    };
  }, from);
  const drew = raw.frames.filter((f) => f[4] > 0);
  const deltas = raw.frames.map((f) => f[1]);
  const gpu = drew.map((f) => f[3]).filter((v) => v >= 0);
  const seconds = (raw.at - from.at) / 1000;
  return {
    seconds: round(seconds),
    drawnFps: round(drew.length / seconds),
    frameMs: {
      median: round(quantile(deltas, 0.5)),
      p95: round(quantile(deltas, 0.95)),
      p99: round(quantile(deltas, 0.99)),
      max: round(Math.max(0, ...deltas)),
    },
    longFrames: {
      over33: deltas.filter((d) => d > 34).length,
      over50: deltas.filter((d) => d > 50.5).length,
      over100: deltas.filter((d) => d > 100.5).length,
    },
    cpuMs: {
      median: round(
        quantile(
          drew.map((f) => f[2]),
          0.5,
        ),
        2,
      ),
      p95: round(
        quantile(
          drew.map((f) => f[2]),
          0.95,
        ),
        2,
      ),
    },
    gpuMs: gpu.length
      ? {
          median: round(quantile(gpu, 0.5), 2),
          p95: round(quantile(gpu, 0.95), 2),
        }
      : null,
    drawCalls: {
      median: quantile(
        drew.map((f) => f[4]),
        0.5,
      ),
      max: Math.max(0, ...drew.map((f) => f[4])),
    },
    triangles: {
      median: Math.round(
        quantile(
          drew.map((f) => f[5]),
          0.5,
        ) || 0,
      ),
      max: Math.round(Math.max(0, ...drew.map((f) => f[5]))),
    },
    longTasks: {
      count: raw.tasks.length,
      ms: Math.round(raw.tasks.reduce((s, t) => s + t[1], 0)),
      max: Math.round(Math.max(0, ...raw.tasks.map((t) => t[1]))),
    },
    waitingMs: Math.round(raw.waiting),
    blankFrames: raw.blank,
  };
}

async function memory({ page, cdp, context }) {
  await cdp.send("HeapProfiler.collectGarbage");
  const heap = await cdp.send("Runtime.getHeapUsage");
  const app = await page.evaluate(() => {
    const p = __probe,
      info = p.three.renderer.info;
    return {
      textures: info.memory.textures,
      geometries: info.memory.geometries,
      programs: info.programs.length,
      liveGlTextures: p.liveTextures,
      textureBytes: p.textureBytes,
      bufferBytes: p.bufferBytes,
      renderbufferBytes: p.renderbufferBytes,
      workers: p.workers,
      people: p.three.scene.children.filter((c) => c.name.startsWith("Human /"))
        .length,
      unknownFormats: p.unknownFormats,
    };
  });
  const out = {
    ...app,
    textureMB: MB(app.textureBytes),
    bufferMB: MB(app.bufferBytes),
    renderbufferMB: MB(app.renderbufferBytes),
    jsHeapMB: MB(heap.usedSize),
    arrayBuffersMB:
      heap.backingStorageSize == null ? null : MB(heap.backingStorageSize),
  };
  for (const k of ["textureBytes", "bufferBytes", "renderbufferBytes"])
    delete out[k];
  if (process.platform === "win32") {
    try {
      const browser = context.browser() ?? null;
      const session = browser ? await browser.newBrowserCDPSession() : cdp;
      const { processInfo } = await session.send("SystemInfo.getProcessInfo");
      const pids = processInfo.filter((p) => /GPU|renderer/i.test(p.type));
      const script = pids
        .map(
          (p) => `'${p.type}:' + (Get-Process -Id ${p.id}).PrivateMemorySize64`,
        )
        .join(";");
      const lines = execFileSync(
        "powershell",
        ["-NoProfile", "-Command", script],
        { encoding: "utf8" },
      )
        .trim()
        .split(/\r?\n/);
      out.processPrivateMB = {};
      for (const line of lines) {
        const [type, size] = line.split(":");
        out.processPrivateMB[type] = round(
          (out.processPrivateMB[type] || 0) + size / 1e6,
        );
      }
    } catch (e) {
      out.processPrivateMB = String(e.message).slice(0, 80);
    }
  }
  return out;
}

async function launch(page, net) {
  net.bytes = net.requests = net.notModified = 0;
  await page.goto(site.url, { waitUntil: "commit" });
  await page.waitForFunction(() => window.__probe?.firstModel > 0, null, {
    timeout: 300000,
    polling: 50,
  });
  const first = await page.evaluate(() => ({
    firstPaintMs: Math.round(
      performance.getEntriesByName("first-contentful-paint")[0]?.startTime || 0,
    ),
    firstFrameMs: Math.round(__probe.firstFrame),
    firstModelMs: Math.round(__probe.firstModel),
    shaderBlockingMs: Math.round(__probe.linkAtFirst.ms),
    programs: __probe.linkAtFirst.count,
    // Files that had arrived by then. A revalidated file counts its headers.
    bytes: performance
      .getEntriesByType("resource")
      .filter((e) => e.responseEnd <= __probe.firstModel)
      .reduce((sum, e) => sum + e.transferSize, 0),
  }));
  return { ...first, MBToFirstModel: MB(first.bytes), bytes: undefined };
}
const result = {
  label: o.label,
  profile: o.profile,
  settings: profile,
  launches: {},
  phases: {},
  memory: {},
};
mkdirSync(o.out, { recursive: true });
const directories = [];
const fresh = () => {
  const d = mkdtempSync(join(tmpdir(), "ritz-bench-"));
  directories.push(d);
  return d;
};
const errors = [];
async function identify(page) {
  result.system ??= {
    ...(await page.evaluate(() => {
      const gl = document.createElement("canvas").getContext("webgl2");
      const id = gl.getExtension("WEBGL_debug_renderer_info");
      const { width, height } = document.querySelector("canvas");
      return {
        userAgent: navigator.userAgent,
        renderer: gl.getParameter(id.UNMASKED_RENDERER_WEBGL),
        dpr: devicePixelRatio,
        viewport: [innerWidth, innerHeight],
        drawingBuffer: [width, height],
      };
    })),
    os: `${process.platform} ${release()}`,
    cpu: cpus()[0].model.trim(),
    memoryGB: Math.round(totalmem() / 2 ** 30),
  };
}
const say = (name, value) => console.log(name, JSON.stringify(value));

// Cold and warm launches. Each sample starts from an empty Chrome profile, which also
// empties the shader cache. The warm launch reuses that profile in a new process.
for (const network of sections.includes("launch")
  ? o.networks.split(",")
  : []) {
  const cold = [],
    warm = [];
  for (let i = 0; i < Number(o.launches); i++) {
    const directory = fresh();
    for (const list of [cold, warm]) {
      const session = await open(directory, network);
      const sample = await launch(session.page, session.net);
      await identify(session.page);

      list.push(sample);
      errors.push(...session.net.errors);
      // Chrome writes its shader and file caches with a delay.
      if (list === cold) await sleep(4000);
      await session.context.close();
    }
  }
  const middle = (list) =>
    Object.fromEntries(
      Object.keys(list[0]).map((k) => [
        k,
        quantile(
          list.map((s) => s[k]),
          0.5,
        ),
      ]),
    );
  result.launches[network] = {
    cold: middle(cold),
    warm: middle(warm),
    samples: { cold, warm },
  };
  say(network, { cold: middle(cold), warm: middle(warm) });
}

async function session(work) {
  const opened = await open(fresh(), "local");
  const { page, net, context } = opened;
  await launch(page, net);
  await identify(page);
  const phase = async (name, action) => {
    const from = await mark(page);
    await action();
    result.phases[name] = await since(page, from);
    say(name, result.phases[name]);
  };
  const remember = async (name) => {
    result.memory[name] = {
      ...(await memory(opened)),
      transferredMB: MB(net.bytes),
    };
    say("memory " + name, result.memory[name]);
  };
  const ready = () =>
    page.waitForSelector("body[data-loaded=true]", { timeout: 120000 });
  await work({ page, phase, remember, ready });
  errors.push(...net.errors);
  await context.close();
}

if (sections.includes("interact"))
  await session(async ({ page, phase, ready }) => {
    const { width, height } = profile.viewport;
    await sleep(4000);
    await phase("rapid", async () => {
      for (let i = 0; i < 24; i++) {
        await page.click(i % 6 === 5 ? "#prev" : "#next");
        await sleep(180);
      }
      await ready();
    });
    await sleep(6000);
    await page.click("#reset");
    await phase("orbit", async () => {
      await page.mouse.move(width / 2, height / 2);
      await page.mouse.down();
      for (let i = 0; i < 240; i++) {
        await page.mouse.move(
          width / 2 + Math.sin(i / 25) * width * 0.35,
          height / 2 + Math.sin(i / 40) * 60,
        );
        await sleep(16);
      }
      await page.mouse.up();
    });
    await page.click("#reset");
    await page.click("#portrait");
    await ready();
    await sleep(600);
    await phase("portrait", () => sleep(5000));
    await page.click("#reset");
    await sleep(1500);
    await phase("paused", () => sleep(5000));
  });

if (sections.includes("loop"))
  await session(async ({ phase, remember }) => {
    await phase("loop", () => sleep(LOOP_S * 1000));
    await remember("realtimeLoop");
  });

if (sections.includes("memory"))
  await session(async ({ page, remember }) => {
    await remember("firstModel");
    await page.evaluate((warp) => (__probe.warp = warp), WARP);
    for (let lap = 1; lap <= 3; lap++) {
      // A lap ends when the first look returns after the last one.
      for (const look of ["09", "01"])
        await page.waitForFunction(
          (n) =>
            document.getElementById("look").textContent.startsWith("Look " + n),
          look,
          { timeout: 300000, polling: 100 },
        );
      await remember("lap" + lap);
    }
  });
result.errors = errors;
site.close();
for (const d of directories)
  rmSync(d, { recursive: true, force: true, maxRetries: 5, retryDelay: 300 });
const file = join(o.out, `${o.label}-${o.profile}-${sections.join("+")}.json`);
writeFileSync(file, JSON.stringify(result, null, 1));
console.log(file, errors.length ? errors : "no page errors");

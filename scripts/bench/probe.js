// Injected before page scripts by scripts/bench/run.mjs. It wraps browser and WebGL
// entry points, so any build of the show is measured the same way.
(() => {
  const three = { renderer: null, scene: null };
  // Three.js announces its renderer and scenes to this target when it exists.
  const tools = (window.__THREE_DEVTOOLS__ = new EventTarget());
  tools.addEventListener("observe", ({ detail }) => {
    if (detail.isScene && !three.scene) three.scene = detail;
    else if (detail.render && detail.info) three.renderer = detail;
  });

  const probe = (window.__probe = {
    three,
    frames: [], // [end, delta, cpu ms, gpu ms, draw calls, triangles]
    longTasks: [],
    link: { count: 0, ms: 0 },
    firstFrame: 0,
    firstModel: 0,
    textureBytes: 0,
    bufferBytes: 0,
    renderbufferBytes: 0,
    liveTextures: 0,
    workers: 0,
    waiting: 0, // ms with the selected look not loaded
    warp: 1, // speed of the clock the show sees
    skip: 0, // ms still to add to it, for exact poses
    blank: 0, // frames drawn with nobody on stage
  });
  new PerformanceObserver((list) => {
    for (const e of list.getEntries())
      probe.longTasks.push([e.startTime, e.duration]);
  }).observe({ type: "longtask", buffered: true });

  const NativeWorker = window.Worker;
  window.Worker = class extends NativeWorker {
    constructor(...args) {
      super(...args);
      probe.workers++;
    }
    terminate() {
      probe.workers--;
      super.terminate();
    }
  };

  const gl2 = WebGL2RenderingContext.prototype;
  let calls = 0,
    triangles = 0,
    context;
  const wrap = (name, before) => {
    const native = gl2[name];
    gl2[name] = function (...args) {
      before.apply(this, args);
      return native.apply(this, args);
    };
  };
  const drawn = (mode, count, copies = 1) => {
    calls++;
    if (mode === 4) triangles += (count / 3) * copies;
  };
  wrap("drawElements", (mode, count) => drawn(mode, count));
  wrap("drawArrays", (mode, first, count) => drawn(mode, count));
  wrap("drawElementsInstanced", (mode, count, type, at, n) =>
    drawn(mode, count, n),
  );
  wrap("drawArraysInstanced", (mode, first, count, n) => drawn(mode, count, n));

  // Bytes by sized internal format. Block formats store 4 x 4 texels.
  const BLOCK = { 0x8e8c: 16, 0x8e8d: 16, 0x83f3: 16, 0x83f0: 8, 0x83f1: 8, 0x93b0: 16, 0x9278: 16, 0x9274: 8, 0x8e8f: 16, 0x8c4f: 16, 0x8c4c: 8, 0x93d0: 16, 0x9279: 16, 0x9275: 8, 0x8e8e: 16 }; // prettier-ignore
  const TEXEL = { 0x8814: 16, 0x881a: 8, 0x8058: 4, 0x8c43: 4, 0x8229: 1, 0x822b: 2, 0x8cac: 4, 0x81a6: 4, 0x88f0: 4, 0x81a5: 2, 0x8c3a: 4, 0x8d70: 16, 0x822e: 4, 0x8236: 4, 0x8230: 8 }; // prettier-ignore
  const unknown = (probe.unknownFormats = {});
  const bytes = (format, w, h) => {
    if (BLOCK[format])
      return Math.ceil(w / 4) * Math.ceil(h / 4) * BLOCK[format];
    if (!TEXEL[format]) unknown[format] = (unknown[format] || 0) + 1;
    return w * h * (TEXEL[format] || 4);
  };
  const textures = new Map(),
    bound = new Map();
  let unit = 0;
  wrap("activeTexture", (u) => (unit = u));
  wrap("bindTexture", (target, texture) => bound.set(unit + ":" + target, texture)); // prettier-ignore
  const store = (target, size) => {
    const texture = bound.get(unit + ":" + target);
    if (!texture) return;
    probe.textureBytes += size - (textures.get(texture) || 0);
    textures.set(texture, size);
    probe.liveTextures = textures.size;
  };
  const mips = (levels, format, w, h, depth) => {
    let size = 0;
    for (let i = 0; i < levels; i++)
      size += bytes(format, Math.max(1, w >> i), Math.max(1, h >> i)) * depth;
    return size;
  };
  wrap("texStorage2D", (target, levels, format, w, h) =>
    store(target, mips(levels, format, w, h, target === 0x8513 ? 6 : 1)),
  );
  wrap("texStorage3D", (target, levels, format, w, h, d) =>
    store(target, mips(levels, format, w, h, d)),
  );
  wrap("texImage2D", (target, level, format, w, h) => {
    if (level === 0 && typeof h === "number" && w > 1)
      store(target, bytes(format, w, h));
  });
  wrap("deleteTexture", (texture) => {
    probe.textureBytes -= textures.get(texture) || 0;
    textures.delete(texture);
    probe.liveTextures = textures.size;
  });
  const sized = (bind, make, drop, key, measure) => {
    const sizes = new Map();
    let current = {};
    wrap(bind, (target, object) => (current[target] = object));
    for (const [name, fn] of Object.entries(measure))
      wrap(name, (target, ...rest) => {
        const object = current[target],
          size = fn(...rest);
        probe[key] += size - (sizes.get(object) || 0);
        sizes.set(object, size);
      });
    wrap(drop, (object) => {
      probe[key] -= sizes.get(object) || 0;
      sizes.delete(object);
    });
  };
  // Element array bindings belong to vertex arrays. Three.js binds before it uploads.
  sized("bindBuffer", "createBuffer", "deleteBuffer", "bufferBytes", {
    bufferData: (data) => (typeof data === "number" ? data : data.byteLength),
  });
  sized(
    "bindRenderbuffer",
    "createRenderbuffer",
    "deleteRenderbuffer",
    "renderbufferBytes",
    {
      renderbufferStorage: (format, w, h) => bytes(format, w, h),
      renderbufferStorageMultisample: (n, format, w, h) =>
        Math.max(1, n) * bytes(format, w, h),
    },
  );
  for (const name of [
    "linkProgram",
    "getProgramInfoLog",
    "getProgramParameter",
    "getShaderInfoLog",
  ]) {
    const native = gl2[name];
    gl2[name] = function (...args) {
      const t = performance.now(),
        out = native.apply(this, args);
      probe.link.ms += performance.now() - t;
      if (name === "linkProgram") probe.link.count++;
      return out;
    };
  }
  const nativeContext = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (...args) {
    const got = nativeContext.apply(this, args);
    if (got instanceof WebGL2RenderingContext && !context) context = got;
    return got;
  };

  // One timer query spans all WebGL work of a frame. Results arrive frames later.
  let timer;
  const pending = [];
  const collect = () => {
    while (pending.length) {
      const [query, frame] = pending[0];
      if (!context.getQueryParameter(query, context.QUERY_RESULT_AVAILABLE))
        break;
      if (!context.getParameter(timer.GPU_DISJOINT_EXT))
        frame[3] = context.getQueryParameter(query, context.QUERY_RESULT) / 1e6;
      context.deleteQuery(query);
      pending.shift();
    }
  };
  const nativeRaf = window.requestAnimationFrame.bind(window);
  let last = 0,
    shown = 0;
  window.requestAnimationFrame = (callback) =>
    nativeRaf((now) => {
      calls = triangles = 0;
      if (context && timer === undefined)
        timer = context.getExtension("EXT_disjoint_timer_query_webgl2");
      let query;
      if (timer && pending.length < 12) {
        query = context.createQuery();
        context.beginQuery(timer.TIME_ELAPSED_EXT, query);
      }
      const start = performance.now();
      shown = shown ? shown + (now - last) * probe.warp : now;
      if (probe.skip > 0) {
        const part = Math.min(50, probe.skip);
        shown += part;
        probe.skip -= part;
      }
      callback(shown);
      const end = performance.now();
      if (query) context.endQuery(timer.TIME_ELAPSED_EXT);
      const frame = [end, last ? now - last : 0, end - start, -1, calls, triangles]; // prettier-ignore
      if (query) pending.push([query, frame]);
      if (timer) collect();
      if (document.body.dataset.loaded === "false") probe.waiting += frame[1];
      last = now;
      probe.frames.push(frame);
      if (calls) {
        probe.firstFrame ||= end;
        const people = three.scene?.children.some(
          (o) => o.visible && o.name.startsWith("Human /"),
        );
        if (people && !probe.firstModel) {
          probe.firstModel = end;
          probe.linkAtFirst = { ...probe.link };
        } else if (people) return;
        if (!people && probe.firstModel) probe.blank++;
      }
    });
})();

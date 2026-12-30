# Performance

Read this before changing the render loop, the cast window, materials or caching.

| Task | Section |
| --- | --- |
| Compare two builds | [Run the benchmark](#run-the-benchmark) |
| See what was gained and on what hardware | [Results](#results-2026-12-30) |
| Know why the code is built this way | [How it stays fast](#how-it-stays-fast) |
| Know what is not proven | [Limits](#limits) |

## How it stays fast

- **One output.** Every frame is drawn into the linear HDR target in `src/portrait.js` and tone mapped once. Drawing to the canvas and to the reflection used to need two programs for each material, and Three.js looked each one up again at every switch.
- **Shaders compile before use.** `src/warm.js` compiles the stage, each person and their shadow programs with `KHR_parallel_shader_compile`. A person joins the scene when their programs and textures are ready. Meshes that need different programs get different materials.
- **Coarser people in side passes.** The shadow map and reflection are drawn first, one level of detail down. Hair keeps its finest level only above 620 pixels of figure height.
- **A bounded cast.** `src/main.js` keeps the six looks around the current one, and up to eight on desktops. Nobody is removed while on stage. `src/show.js` counts the users of each map, so a shared body skin outlives any one person. Main-memory copies are dropped after upload.
- **No redraw at rest.** A paused show draws one last frame at full resolution and stops.
- **Render scale.** `src/quality.js` lowers it, to 0.6 at least, when frames take over 22 ms (36 ms on touch screens) and fewer pixels help. Attempts to go back up are spaced four times further apart after each failure. `npm run check` tests that it settles.
- **Caching.** Models and maps carry content versions and are cached for a year. `scripts/versions.mjs` writes the model versions and `npm run check` compares every file with its version.

## Run the benchmark

The probe wraps WebGL and `requestAnimationFrame` from outside, so it measures any build of the show without hooks in the app. `scripts/bench/serve.mjs` applies the `_headers` of each build.

```sh
npm run build                 # keep a copy of dist from each revision
bash scripts/bench/suite.sh <dist> <label> desktop   # interaction, launches, one lap in real time
node scripts/bench/run.mjs --dist <dist> --label <label> --only memory   # three laps on a fast clock
node scripts/bench/table.mjs work/bench <old label> <new label> desktop
node scripts/bench/pairs.mjs <old dist> <new dist>   # identical poses side by side
npm run stress                # rapid changes, eviction, pause, rotation, slow network, lost context
```

Run timed sections alone on an idle machine. Check that both results name the same WebGL renderer: Chrome may pick another adapter on a machine with two. A remote-desktop session can hold Chrome to about 32 frames a second. Add `BENCH_ARGS="--chrome=--disable-gpu-vsync --disable-frame-rate-limit"` to measure throughput instead.


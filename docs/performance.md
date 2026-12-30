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

## Results, 2026-12-30

*Before* is revision `76b7c74`, *after* is `be4f082` for launches and `ce839d7` for frames and memory, which draw the same way. All values are measured. Raw files are in [performance/results](performance/results/), where *after* is called `final`.

Hardware: Dell laptop, Core i9-13950HX, RTX 2000 Ada, Windows 11, Chrome 159 headless at 60 Hz. WebGL renderer `ANGLE (NVIDIA, NVIDIA RTX 2000 Ada Generation Laptop GPU, Direct3D11 vs_5_0 ps_5_0)`. Desktop is 1920 × 1080 at DPR 1. **Phone is an emulation**: 390 × 844 at DPR 3 (drawn at 643 × 1392), touch, and the CPU slowed four times. Its GPU is the laptop's. Launches are medians of three, each cold one from an empty Chrome profile. The driver keeps its own shader cache.

| | Desktop before | Desktop after | Phone emulation before | Phone emulation after |
| --- | ---: | ---: | ---: | ---: |
| **Launch, first person visible** | | | | |
| Cold, local network | 8.1 s | 1.1 s | 6.5 s | 2.1 s |
| Warm, local network | 8.2 s | 1.1 s | 7.9 s | 2.5 s |
| Cold, 9 Mbit/s and 85 ms | 22.2 s | 18.5 s | 23.7 s | 19.1 s |
| Warm, 9 Mbit/s and 85 ms | 6.6 s | 1.2 s | 6.7 s | 2.8 s |
| Stage visible, cold, 9 Mbit/s | 22.2 s | 5.0 s | 23.7 s | 5.6 s |
| Main thread blocked by shaders, cold, local | 5.9 s | 0.02 s | 3.0 s | 0.02 s |
| MB received by first person | 19.4 | 18.2 | 19.4 | 18.2 |
| **One lap of 16 in real time** | | | | |
| Frames a second | 56.5 | 59.2 | 12.8 | 23.8 |
| Median / p95 frame | 16.7 / 16.8 ms | 16.7 / 16.8 ms | 50 / 200 ms | 33.4 / 83.3 ms |
| Longest frame | 1400 ms | 233 ms | 2467 ms | 567 ms |
| Frames over 50 ms | 15 | 7 | 536 | 315 |
| Long tasks in all | 6.1 s | 0.9 s | 86.6 s | 26.1 s |
| Script time a frame, median | 2.9 ms | 1.7 ms | 25.4 ms | 14.5 ms |
| Draw calls, median | 156 | 140 | 134 | 121 |
| Triangles, median | 1.68 M | 0.98 M | 1.52 M | 0.87 M |
| **After that lap** | | | | |
| People loaded | 16 | 8 | 16 | 7 |
| Textures / geometries | 148 / 225 | 64 / 130 | 137 / 210 | 60 / 118 |
| Shader programs | 99 | 40 | 94 | 40 |
| Texture memory | 424 MB | 230 MB | 400 MB | 151 MB |
| JavaScript array buffers | 658 MB | 127 MB | 651 MB | 114 MB |
| Renderer process | 1245 MB | 798 MB | 1249 MB | 727 MB |
| GPU process | 1690 MB | 897 MB | 1516 MB | 719 MB |
| **Rapid look changes** | | | | |
| p95 / longest frame | 50 / 1117 ms | 33 / 400 ms | 400 / 1683 ms | 117 / 483 ms |
| **Paused** | | | | |
| Frames drawn a second | 59.8 | 0 | 20.3 | 0 |

Memory does not grow with laps in either build. On a Ryzen 9 5950X with an RTX 3060, the GPU process of the desktop profile stood at 1600, 1594 and 1594 MB after laps one to three before, and at 992, 1056 and 987 MB after. The amount moves with whoever is loaded.

GPU time, uncapped on that RTX 3060: 1.6 ms before and 1.35 ms after for a frame of the desktop orbit, 3.2 and 2.3 ms during rapid changes. The Dell gives no GPU times for the old build.

The first phone orbit on the Dell came out worse after (19.6 against 21.4 frames a second). Two alternating repeats gave 41 and 27 after against 23 and 18 before, so single phone runs there vary by a factor of two. Judge that profile by repeats.

A full lap downloads 134.5 MB in both builds. Later laps and visits come from the cache.

### Pictures

The same poses, before on the left and after on the right. The Sound button differs because `d98fd1f` turned sound on in between.

![Desktop, full body and face](performance/desktop-pairs.webp)

![Phone viewport, full body and face](performance/phone-pairs.webp)

### Trade-offs

- Lamps and glass blend in linear light at every distance. The old wide view blended them after tone mapping, and the look jumped when a close-up began. The glow is now a little warmer in the wide view.
- The reflection and shadows use a coarser figure. Hair beyond close range does too.
- Somebody who left has to be decoded again on the next lap, from the cache, a few milliseconds at a time.
- A look that is not loaded yet shows the stage and the status line where the old build froze. Rapid changes on the phone emulation drew 20 to 29 such frames.
- Music starts with the first person or the first gesture. Starting it at page load put 4 MB in front of the models at 9 Mbit/s.
- Correction shapes that stay under 1 % on the runway, and unused face shapes, are dropped when a model loads.

## Limits

- **No real phone was measured.** None was attached and the Mac was offline. The target of 30 frames a second on a midrange phone is not shown to be met: the emulation reaches 23.8 over a lap, with a slowed CPU and a laptop GPU.
- The target of 60 on a desktop is met on the laptop above except for 7 frames over 50 ms in 123 seconds.
- A cold visit on a slow connection is bound by 18 MB of models and maps. Smaller files for a first person would be the next step.
- Safari and Firefox were not tested. The render scale was tested in simulation, not on a device that needs it.
- Hidden tabs were tested only through a lost graphics context. Browsers stop `requestAnimationFrame` there by themselves.

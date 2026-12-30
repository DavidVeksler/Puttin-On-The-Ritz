# The lake and Sky Balcony

The scene runs from the three files in `public/environment/` and the geometry in [environment.js](../src/environment.js). The demo needs no running Concordia instance. The source references below identify the files in the Concordia Space Habitat checkout used on 2026-12-30. See [the scene catalog](https://concordia.davidveksler.com/scenes/) for the original locations.

## What came from Concordia

- **Sky Balcony.** `balcony.glb` derives from `public/models/balcony-kit.glb`, built by `scripts/assets/blender/balcony_parts.py`. It retains the overlook structure, glass rail, lanterns, benches and viewing scopes. The show replaces the narrow access walk and floorboards with a runway, two backstage entrances and a fluted shell. The platform faces the lake at the aft wall here. Concordia places the original overlook at the forward wall.
- **Aft end wall.** `src/end-wall-look.ts` and `src/end-wall-windows.ts` supply the six-slab bays, every fourth heavy pilaster, stepped cornice and stable room hashes. The demo wraps four floors around a lake of radius 42 m. It reduces the original wall to 32 bays, 384 window images in a single mesh and repeated structural parts grouped by material. The room art comes from Concordia's `public/textures/interiors/wall-rooms.ktx2`.
- **Night sky.** `night-1.avif` is the original rotor one Orion Nebula texture from `public/textures/sky/`. The projection and hashed stars adapt `src/sky/face-material.ts` and `src/sky/night-images.ts`, angled to show the nebula above the wall. Image credit according to Concordia's `assets/night-sky-sources.json` dated 2026-12-07: NASA, STScI, Caltech/IPAC. [Original image record](https://www.stsci.edu/contents/media/images/01M8PTXZE1G93VD0VKC93WE705). The MIT code license does not cover this image.
- **Lake.** The six gravity waves in `src/water/waves.ts` supply the GLSL wave function, with a second pass at a finer scale. The runway and water use one 768 × 512 planar reflection, drawn before the frame with the cast one level of detail coarser. The water sits 62 cm below the mirror plane, so its rippled reflection only approximates the exact parallax. Reflections of the actors on the runway use the deck plane itself.

## Adapting the scene

The coordinate system uses metres. The polished deck is at y = 0 from z = −12 to 0, with its edges at x = ±1.65. The cast enters and leaves along z = −13. Keep the wings aligned with the path in [show.js](../src/show.js). To change the balcony width, adjust the lantern sprite positions with the kit scale.

To regenerate the lightweight balcony, decode the meshopt geometry with glTF Transform, remove its baked texture and second UV set, and keep triangles whose three original x coordinates are at most 1.19 m. Omit the timber decking below 0.805 m. Prune unused data and apply medium meshopt compression.

To rebuild `rooms.webp`, use KTX Software to extract mip level 1 as RGBA8 for layers 0, 1, 3, 4, 5, 7, 9, 11, 14, 16, 18, 20, 21, 23, 25 and 26. Each room uses the 256 × 128 back wall at (0, 256). Composite the furniture panels at (256, 128), (0, 128), (256, 0) and (0, 0) in that order over the wall. Pack the results row by row into a four by four atlas and encode as lossless WebP.

# Character finishing pipeline

Start with a rigged character from the [generator](../generator/README.md). The tools measure the eye sockets and skull, build face textures and hair, replace the eyelashes, and bake ambient shading. Export writes a new meshopt-compressed GLB with four levels of detail, KTX2 textures and a character entry. The source rig and its facial expressions stay intact.

![The lookout before and after the model-based pass in the same studio lighting](comparison.webp)

The original lookout is on the left. The right image uses the tight curl cut and the estimated lid opening. The model-only pass uses a common lid target, so the resting expression can change.

## Reproduce the example

Work in this directory. Install Node 22.12 or newer, Python 3.11 or newer with a virtual environment, and [KTX-Software](https://github.com/KhronosGroup/KTX-Software/releases). Put both `ktx` and `toktx` on PATH or set `KTX_BIN` to the directory containing them.

```sh
npm ci
python -m pip install -r requirements.txt
npx playwright install chromium
npm run check
npm run example
```

The example starts its own local Vite server on port 5389 and closes it when finished. Chromium needs WebGL 2. The included lookout runs without Blender, another checkout, external images, model weights or an API key.

- Inspect `out/comparison.jpg` for five angles before and after the pass.
- Find the exported model in `out/export/public/models/humans/lookout.glb`. The exporter checks the original vertex layout and the example verifies that the packed meshes retain the face shape names.
- Use `out/export/human-characters.json` and `out/export/public/textures/humans/` with the baseline body and shared maps under `baseline/public/textures/humans/`. The GLB stores geometry and rigging. The Concordia Three.js materials apply the external maps and shading.
- Repeating the example replaces generated files under `out/`. The exporter always writes there. Each export writes a fresh character manifest for the requested IDs.

## Change the haircut

After the example, run `npm run dev` in one terminal. The empty canvas is a bench controlled by Playwright. Use another terminal here to generate a cut, fit it to the sample head and render a contact sheet.

```sh
python tools/hair.py cut parted
python tools/look.py out/parted.jpg studio lookout:parted
```

To export that style, change the lookout's `cut` in [people/people.json](people/people.json) to `parted`, then run these commands with the bench open.

```sh
node tools/ship.mjs lookout
node tools/shapes.mjs baseline/public/models/humans out/export/public/models/humans
```

[tools/hair.py](tools/hair.py) defines ten shared cuts. [src/hair-cut.ts](src/hair-cut.ts) adapts the cards to the measured skull, drapes long cuts against the body and thins them at lower detail. The separate guided ponytail mode needs source scalp and strand guides. For a finished ponytail without its guides, `node tools/loose.mjs <model.glb>` thins the loose strands to single hairs. `node tools/shoes.mjs <model.glb> <donor.glb>` replaces damaged shoes, `python tools/flats.py <outfit.npz> <body.npz> <out.npz>` models pointed flats on the mannequin of a wardrobe outfit (Python with SciPy, OpenCV and scikit-image; `BLENDER` names the Blender program), and `node tools/creases.mjs <model.glb> <garment>` relaxes folds that read as splits. `node tools/nape.mjs <model.glb>` softens the shade that hair and collars leave on the neck and upper back. `node tools/temples.mjs <model.glb>` regrows the sideburns of the `short` and `parted` cuts in fine strands. `node tools/hang.mjs <model.glb> --longer 0.08` lets a top that nips in at the waist and flares at the hem hang straight from chest to hips.

## Tailor a suit

`tailor/suit.py` models a jacket, shirt, tie, trousers and shoes on a person's own body, and `tailor/dress.mjs` puts them into the finished model in place of the old clothes. Face, hair, eyes and hands stay. The first command runs in `generator/` after `build.ps1 -Only callum -SkipSkin`, with `BLENDER_USER_RESOURCES` set to its `cache/blender-user`. The others run here and take about 40 seconds.

```sh
blender -b --python-exit-code 1 --python blender/tailor_body.py -- callum cache/humans/callum-tailor.npz
python tailor/suit.py ../generator/cache/humans/callum-tailor.npz out/tailor/callum
node tailor/dress.mjs <finished.glb> out/tailor/callum <out.glb>
```

Start from a finished model that still has the skin its new clothes leave bare. For Callum that is his model at commit `0a07c8b`. The measurements at the top of `suit.py` (hem, break, buttons, gorge) are his; set them again for another body. The dyes and fabrics are five entries under `look.cloth` in `assets/human-characters.json`: jacket, trousers, shoes, shirt, tie. Then follow [docs/clothing.md](../docs/clothing.md) to check it.

## Bring another character

For a person built by the generator, `node ../generator/tools/to_pipeline.mjs <id> --cut bob` puts every input below in place. Then run `npm run example -- <id>`. To add one by hand:

The baseline must match Concordia's human mesh names, skin atlas, bind poses, eye geometry, morphs and head metadata. An arbitrary GLB or a portrait alone does not contain these inputs. The roster records the original cast, but only the lookout's pre-finish model and maps are bundled. Add the corresponding entry to `baseline/assets/human-characters.json`, the GLB in `baseline/public/models/humans/`, and the character's color, normal and mask KTX2 files in `baseline/public/textures/humans/`. Set `body` to `own` in the wardrobe table to keep the character's skin. A shared body requires the donor's extracted `out/<donor>/body.png` and KTX2 maps.

For a character without portraits, run the bench, build the chosen cut and sheets, run `python tools/from_model.py <id>`, then export with `node tools/ship.mjs <id>`. The model pass uses the existing skin's head tile and estimates fine relief from local contrast. The original skull reference and roughness prior are supplied as numeric assets so no upstream face fits are required.

### Optional three-view portrait pass

The production portrait pass starts after camera solving, segmentation and head fitting. Supply those intermediate files from your own process in `inputs/people/<id>/`. Use the same topology across the batch.

| File | Contents |
| --- | --- |
| `fit.npz` | Numeric arrays `verts` in metres, `faces` as triangle indices, `tri_uvs` per corner, and `region_labels` per vertex |
| `face.npz` | `eyes` with the fitted eye centres |
| `front-eyelid_landmarks.npy` | Two 16-point lid outlines in image pixels |
| `cameras.json` | Each view's width, height, intrinsics K, rotation R and translation t, using camera coordinates R x + t |
| `<view>.png` | Square front, three_quarter_left and three_quarter_right portraits |
| `masks/<view>-<region>.png` | Grayscale masks for face, eyes, brows, lips, hair and scalp_hair |

Use Bash and Blender 5 with Cycles and OpenImageIO. Set `BLENDER5` to the Blender executable if needed. Set `CYCLES_BACKEND` to the available GPU backend (default OPTIX). With the bench running, use `bash tools/run.sh <id>` then `node tools/ship.mjs <id>`. The light stage renders directional responses of the fitted head. The face solver estimates illumination with nonnegative least squares, merges views and writes color, slopes and roughness. The gate measures skin color, variation, detail and eye differences against the front image. Remove cached light sets and `out/chart.npz` when changing the fit or UV topology.

## Source and licensing

Code is MIT under the [repository license](../LICENSE). Adapted from concordia-people revision `00f2b1fbb31a61b35807afa699c99f95d1f2bd8d`. The baseline runtime comes from the frozen Concordia input set recorded against `1305c6c8c0c629949c3b610fb8233c6b930d05c2`. The adult lookout uses the Blender Studio Human Base Meshes and MakeHuman hm08 CC0 sources plus project-generated geometry and textures. See [source records](baseline/human-sources.json) from Concordia, reviewed 2026-12-30. The sample includes the mean skull of three fitted heads and the mean roughness channel of four solved face maps. Portrait source files, fitting models and build-tool binaries stay outside the repository.

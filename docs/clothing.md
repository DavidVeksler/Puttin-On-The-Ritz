# Clothing in motion

The garments are fitted to each body in Concordia and shipped here as finished GLBs. `scripts/inspect/` holds any look at a chosen instant of the walk and measures its clothes.

| Command | Use |
| --- | --- |
| `npm run check` | Includes `mesh.mjs --check`: torn cloth edges in every model at all four levels of detail. No browser needed. |
| `npm run test:clothes` | Poses all looks in Chrome from four sides on the street, in the blend, on the runway, at the pause and at the exit. About 12 seconds. Part of `npm test`. |
| `node scripts/inspect/faults.mjs` | The full matrix: every stage and phase at each level of detail. About 35 seconds. Add look IDs to narrow it. |
| `node scripts/inspect/faults.mjs --models <folder>` | The same for another build of the models, for a comparison. |
| `node scripts/inspect/sheet.mjs out.png '<json>' 4` | A contact sheet of chosen shots, such as `[{"id":"callum","stage":"runway","at":0.25,"view":"left","level":0}]`. Needs FFmpeg. |
| `node scripts/inspect/mesh.mjs <model.glb>` | Lists the openings and tears of one model with their places. |

The detector counts three things in thousandths of the figure's pixels: `skin` enclosed by cloth, `gap` where the background shows through the figure and `inside` where the back of the cloth faces the camera. Some of each is right. Ankles show between hem and shoe, light passes between arm and waist, and an open cover-up shows skin. The limits in `scripts/inspect/limits.json` are therefore set per look, and the check fails when a look gets worse. After a repair, look at a contact sheet, then record the new limits with `--accept` on `faults.mjs --quick` and on `mesh.mjs`.

## Rules for a garment export

- Cut a sleeve or trouser leg only through cloth weighted to that limb. Cutting by position alone also cuts the side of the shirt beside the forearm.
- Close cut edges, and give new points the weights of their neighbors.
- Weight stacked layers alike, so an inner sheet does not pass through the outer one in a stride.
- Keep hem points when reducing detail.
- Remove skin only where cloth covers it with a margin in every pose.
- Bake shade on both sides of the cloth with a floor, since a stride opens folds that the bind pose hides.
- Skirts need the eight `walk` shapes at all four levels of detail, fitted to the gait in `src/humans/walk.ts`. `src/show.js` sets their share from the whole walk in the blend between the two gaits.

## Tops that nip in and flare

`pipeline/tools/hang.mjs` lets a top hang straight from the chest to the hips, clear of the trousers, and lengthens it. Jiho's polo had been fitted to a body narrower than his trousers: it narrowed under the arms, stood 4 cm off at the hem and ended at the waistband. It is now 8 cm longer. The part on the hips takes the weights of the trousers under it.

## The tailored suit

Callum's navy jacket, shirt, tie, trousers and shoes are modelled on his own body by `pipeline/tailor/`, with no outside asset. Commands are in [pipeline/README.md](../pipeline/README.md).

- Every piece is a sheet of its own: lapels, collar, flaps, tie and buttons lie on the jacket. Their open edges count as tears in `mesh.mjs`, so his limits there are 9 to 13 m. Judge a change against his own numbers and by eye.
- Jacket and trousers share the same rounded weights at the hips (`round_hips`), so the front hem stays level and no thigh comes through in a stride.
- What lies on top lays its shade on the jacket by distance from its edge (`beside`). Without it the lapels vanish at the size of a cast picture.
- The farthest level goes without that shade, which its triangles would smear. At the two far levels the linings and small trim are left out and the layers stand off further. Otherwise they show through as specks.

## Known remaining defects

- Freya: the hem creases between the thighs at runway phase 0.25, and a little thigh shows at the edge.
- Xiu: the calf shows at the back slit around runway phase 0.
- Elise: the front hem of the cover-up is uneven beside the bag.
- Nadia: a crease under the left cuff and a dark patch at the back of the shoulder.
- Marchetti: a dark strip under the arm on the street stride.
- Facundo: a small dark spot on the trouser leg.
- Mei: a dark mark on the nape.
- Callum: a thin dark line between lapel and collar stand beside the neck, seen only from close by.

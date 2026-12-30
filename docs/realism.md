# Faces, hair, hands and feet

How the people hold up at close range, how to compare two versions of them and what is still weak.

## Compare

`scripts/inspect/faces.js` draws the show's own cast, choreography, night and lens from any angle at a held instant. It also has a neutral studio for diagnosis.

```sh
node scripts/inspect/portraits.mjs work/faces            # all looks: front, three-quarter, profile and the show's frame, in both lights
node scripts/inspect/portraits.mjs work/faces imogen     # one look
MODELS=<folder> node scripts/inspect/portraits.mjs work/old   # another build of the models
```

Blinks fall at fixed moments of each person's clock. Compare at `t` 1.8, where nobody has their eyes shut.

## Rules

- **Eye contact** (`src/humans/hero.ts`, `attend`). At the front mark a person looks at the camera wherever it is. The head turns from where the face already points, because people stand with their heads a little to one side. The eyes close the rest of the way, each for itself, so they converge on a near viewer. Lids that hang at rest lift by a third. The interest fades beyond about 55 degrees to the side.
- **Smile** (`greets` in `assets/human-characters.json`). Who looks at the camera smiles by this much, 0.75 if it is not given. Imogen has 1.2, a small closed smile. Above 1.5 the mouth stretches.
- **Lids and eyeballs** (`eyeMaterial`). Light baked into the eye counts for a third. The bake is black wherever the lids covered the eye at that time, and it showed as a line under the eye when they moved. `lidShade` darkens the eye along the lids where they are now.
- **Hairline** (`skinMaterial`, `FACE_COLOR`). The painted scalp fades toward its edge as short strokes on skin. The skin between them is read from a centimetre outside the hair.
- **Temples** (`FACE_COLOR`). A face picture holds its sitter's own sideburns, cut off at the picture's edge. Beyond the brows the shared skin shows in their place, on every face.
- **Napes** (`pipeline/tools/nape.mjs`). The bake took hair and collars for solid bodies, so necks had black shade with hard edges. The tool lifts that shade, spreads it over 22 mm and evens the direction light comes from. All 16 models have been through it. Run it on a new model before it ships.
- **Sideburns** (`pipeline/tools/temples.mjs`). The short cuts laid cards as wide as they are long straight back over the temple. The tool takes those out and grows fine strands down in front of and over the ear, along the edge of each person's own ear, at all four levels of detail. Used on Jiho and Callum.
- **Locks** (`src/humans/hair.ts`). A card narrows to a lock toward its end, more on short cuts. The coat under the cards stays whole.
- **Hair edges.** Coverage goes to the four samples of the lens target (`alphaToCoverage`), so edges are antialiased without sorting or blending.
- **Loose strands** (`pipeline/tools/loose.mjs`). Single hairs that hang close. `pipeline/tools/hair.py` makes new ponytails by the same rule.
- **Standing** (`HeroWalk.stand`). The pose the models ship in was set for bare feet and spread fingers. At the front mark it is lifted by what the shoes reach below the floor, and hands that hold nothing take the walk's fingers. Before, shoes sank 13 to 45 mm into the deck.
- **Contact shade** (`src/contact.js`). Both floors darken under each sole, wider and fainter as the foot lifts. It replaces the baked patch in the models, which stayed behind when the feet moved. It covers eight feet at a time.
- **Shoes** (`pipeline/tools/shoes.mjs`). Moves the shoes of another build of the same person into a finished model, with the skin that is cut to them. The clothes stay untouched. Marchetti and Freya have laced shoes from the wardrobe this way. `--below 0.18` takes only the skin of the feet and ankles from the donor.
- **Imogen's flats** (`pipeline/tools/flats.py`). Pointed flats modelled for this show on the foot of the wardrobe's mannequin: an almond toe, a low bound opening, a thin sole and a small heel. Own work under the project's MIT license, with no outside asset. The faces must point outward. Turned inward, the shadow map draws bands on the leather and the lining lies outside.
- **Folds** (`pipeline/tools/creases.mjs`). Relaxes cloth that folds back over itself, which reads as a split. Used on the trousers of Osei and, with `--reach 0.06`, of Jiho.

To look at hands, feet or cloth, give the bench joints: `bench.shoot({ id, t: 1.8, on: ["LeftFoot", "RightFoot"], away: 1, rise: 0.3 })`.

## Evidence, 2026-12-30

Old and new builds were drawn at the same instants, two views of each person at 900 pixels. The 32 pairs were put in random order with random sides. One language model judged them without the key. It is a single judge, and the gaze is visible in most pairs, so its overall vote partly follows the eyes.

| Question               | New preferred | Tie | Old preferred |
| ---------------------- | ------------- | --- | ------------- |
| More like a photograph | 31            | 1   | 0             |
| Hair and hairline      | 15            | 17  | 0             |
| Eyes and gaze          | 31            | 1   | 0             |

The judge saw a ridge along two foreheads. It was fixed afterwards, and so was a notched front hairline on Mara. These two fixes were not judged again.

Orbiting on a Radeon AI PRO R9700 at 1920 by 1080, two runs of each build: GPU time per frame 0.79 and 0.76 ms before, 0.78 and 0.78 ms after. Texture, geometry and render buffer memory after three laps are equal. The models grew by 3 KB in all.

## Still weak

- Hair is made of flat cards. Broad cards still show at the front of Jiho's and Callum's fringe, and the cards at the temples of the long cuts look like blocks up close.
- Marchetti's crop still shows small dark flecks from the side.
- The shade baked on clothes has the same hard edges that the necks had: dark blotches on the back of Nadia's blouse, for example.
- Skin is even and waxy at the cheeks, with strong shine on the lit side.
- Trouser hems are uneven at the shoe on Marchetti, Callum and Daichi, and Marchetti's laces come through the right hem in places. The rims of the shoes on Imre, Nadia, Jiho and Xiu are ragged.
- The ribs of Jiho's knit run in waves, because they follow the garment's stretched coordinates. Other weaves are too fine to see beyond half a metre.

# Faces and hair

How the people hold up at face distance, how to compare two versions of them and what is still weak.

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
- **Lids and eyeballs** (`eyeMaterial`). Light baked into the eye counts for a third. The bake is black wherever the lids covered the eye at that time, and it showed as a line under the eye when they moved. `lidShade` darkens the eye along the lids where they are now.
- **Hairline** (`skinMaterial`, `FACE_COLOR`). The painted scalp fades toward its edge as short strokes on skin. The skin between them is read from a centimetre outside the hair.
- **Locks** (`src/humans/hair.ts`). A card narrows to a lock toward its end, more on short cuts. The coat under the cards stays whole.
- **Hair edges.** Coverage goes to the four samples of the lens target (`alphaToCoverage`), so edges are antialiased without sorting or blending.
- **Loose strands** (`pipeline/tools/loose.mjs`). Single hairs that hang close. `pipeline/tools/hair.py` makes new ponytails by the same rule.

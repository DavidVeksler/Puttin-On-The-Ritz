# Runway content

Edit cast order and outfits in `assets/runway.json`. The displayName in `assets/human-characters.json` follows the actor across outfits. Match Concordia and both pipeline manifests when editing a name. The front mark in `src/show.js` and timing drive automatic framing in `src/main.js`. Confirm a new character's actor ID, shared skin and cut sheet in `assets/human-characters.json` and supply the matching GLB and KTX2 maps. After changing a GLB run `node scripts/versions.mjs`: browsers cache models and maps for a year under their content versions, and `npm run check` fails when a version is out of date. See [the character pipeline](../pipeline/README.md) and [environment](environment.md).

The production deploy copies the supplied Live Room MP3 into the site. Sound defaults to on: it plays when the first person is ready where the browser allows autoplay, otherwise on the first click, tap or key press, which also starts it sooner. The wait keeps the recording from competing with the first model on a slow connection. The Sound button mutes it. The music loops independently of the motion controls. The WAV master stays with music-local.

The Cast grid fetches its portraits only when opened. Run the browser test to capture mobile close-ups, then use node scripts/portraits.mjs to refresh public/cast with lossless WebP thumbnails. The script needs FFmpeg.

The Full body button in the grid shows `public/cast/full`. With the dev server open, `node scripts/bodies.mjs` photographs every look at the front mark and writes them as AVIF. Refresh both sets after a change to an outfit.

# Runway content

Edit cast order and outfits in `assets/runway.json`. The displayName in `assets/human-characters.json` follows the actor across outfits. Match Concordia and both pipeline manifests when editing a name. The front mark in `src/show.js` and timing drive automatic framing in `src/main.js`. Confirm a new character's actor ID, shared skin and cut sheet in `assets/human-characters.json` and supply the matching GLB and KTX2 maps. See [the character pipeline](../pipeline/README.md) and [environment](environment.md).

The production deploy copies the supplied Live Room MP3 into the site. Sound defaults to on: it plays on load where the browser allows autoplay, otherwise on the first click, tap or key press. The Sound button mutes it. The music loops independently of the motion controls. The WAV master stays with music-local.

The Cast grid fetches its portraits only when opened. Run the browser test to capture mobile close-ups, then use node scripts/portraits.mjs to refresh public/cast with lossless WebP thumbnails. The script needs FFmpeg.

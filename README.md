# Puttin’ On the Ritz

[Watch the runway](https://theritz.davidveksler.com/) · [Build a character](pipeline/README.md) · [Explore the setting](docs/environment.md)

Sixteen people from Concordia walk the Sky Balcony over a night lake. Each arrives in a normal walk, narrows their stride on the runway, pauses for a close-up and turns back. The browser renders the show in real time.

![The runway](docs/marketing-assets/runway.webp)

## Build a character

The [pipeline](pipeline/) measures a rigged head, builds skin and hair maps, fits eye details and exports four levels of detail. The included lookout example works offline after dependency installation. The optional portrait path starts from fitted head data. See the [input requirements and commands](pipeline/README.md).

## Study the results

The demo uses sixteen finished Concordia models. [The renderer](src/humans/) applies their skin, eyes, clothing and hair materials. [The choreography](src/show.js) blends two variations of Concordia's gait at the balcony threshold. [Camera control](src/main.js) frames each face by height.

![Imogen in portrait mode](docs/marketing-assets/portrait.webp)

## Run locally

Use Node 22.12 or newer and a WebGL 2 browser.

```sh
npm ci
npm run dev
```

Open [localhost port 5392](http://127.0.0.1:5392/). Supply your own soundtrack at `public/live-room.mp3` for local playback.

Open **Cast** to see all 16 portraits. Select a face to pause on that look, then press Play to resume the runway. Drag to orbit, scroll to zoom and right-drag to pan. On touch screens use one finger to orbit and two to pinch or pan. Space pauses the show. The arrow keys select looks. The portrait button holds a face for inspection. R restores automatic framing.

Run `npm run check` for TypeScript, metadata, file size and production build checks. With the dev server open and Chrome installed, run `npm test` for desktop and phone viewport tests and the [clothing check](docs/clothing.md). Screenshots go to `work/`.

## Sources and terms

The code is [MIT licensed](LICENSE). The runtime and models derive from Concordia Space Habitat revision `81482aa5d0dcdcdeec94143f2dc4d9ab4df81a44`. See the [character sources](assets/human-sources.json), [pipeline notices](pipeline/README.md#source-and-licensing) and [environment credits](docs/environment.md). The Orion Nebula projection is credited to NASA, STScI and Caltech/IPAC. The hosted recording and sky image are outside the MIT grant. Three.js, Basis Universal and the typefaces retain their respective licenses in [public](public/).

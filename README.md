# Puttin’ On the Ritz

[Watch the runway](https://theritz.davidveksler.com/) · [Watch the film on YouTube](https://youtu.be/GkESZVqAOnE) · [Generate a character](generator/README.md) · [Explore the setting](docs/environment.md)

Sixteen people from Concordia walk the Sky Balcony over a night lake. Each arrives in a normal walk, narrows their stride on the runway, pauses for a close-up and turns back. The browser renders the show in real time.

![The runway](docs/marketing-assets/runway.webp)

## Download the characters

**The entire character set is free to download and reuse**, commercial work included, under the [MIT license](LICENSE). Keep the copyright and license notice with copies.

![The cast: sixteen faces](docs/marketing-assets/cast.webp)

![The cast at full length](docs/marketing-assets/cast-full.webp)

[Download everything as a ZIP](https://github.com/DavidVeksler/Puttin-On-The-Ritz/archive/refs/heads/main.zip) or clone the repository. All sixteen are in it:

- [Models](public/models/humans/): one rigged GLB per character with four levels of detail, compressed with meshopt.
- [Textures](public/textures/humans/): KTX2 skin, face, hair and cloth maps. They are separate from the GLBs.
- [Materials](src/humans/): the Three.js code that joins the two. [Character data](assets/human-characters.json) names the maps each model uses. The walk is code as well, so the GLBs hold no animation clips. Other engines need their own materials.

## Build a character

Two stages, both in this repository:

1. The [generator](generator/README.md) turns one line of description into a rigged, dressed character. It draws reference pictures of an invented person, fits a head to them and builds the body, pose, clothes, hair and skin in Blender. Rebuilding a bundled person needs only a CPU. Generating a new one needs a large GPU, Krea 2 and [charbaby](https://github.com/directed-games/charbaby), a separate MIT project that fits the head.
2. The [finishing pipeline](pipeline/README.md) measures the head, builds face and hair maps, fits eye details and exports four levels of detail. Its lookout example works offline after dependency installation.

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

Open **Cast** to see all 16 portraits, and press **Full body** there to see the outfits head to toe. Select a face to pause on that look, then press Play to resume the runway. Drag to orbit, scroll to zoom and right-drag to pan. On touch screens use one finger to orbit and two to pinch or pan. Space pauses the show. The arrow keys select looks. The portrait button holds a face for inspection. R restores automatic framing.

Run `npm run check` for TypeScript, metadata, file size and production build checks. With the dev server open and Chrome installed, run `npm test` for desktop and phone viewport tests and the [clothing check](docs/clothing.md). Screenshots go to `work/`.

## Sources and terms

The code and the sixteen characters, with their models and textures, are [MIT licensed](LICENSE). The runtime and models derive from Concordia Space Habitat revision `81482aa5d0dcdcdeec94143f2dc4d9ab4df81a44`. See the [character sources](assets/human-sources.json), [generator sources](generator/README.md#sources-and-licenses), [pipeline notices](pipeline/README.md#source-and-licensing) and [environment credits](docs/environment.md). The Orion Nebula projection is credited to NASA, STScI and Caltech/IPAC. The hosted recording and sky image are outside the MIT grant. Three.js, Basis Universal and the typefaces retain their respective licenses in [public](public/).

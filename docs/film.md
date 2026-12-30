# Demo film

A 148-second film at 2560 × 1440 and 60 frames a second: all sixteen looks once, over the whole Live Room recording. It is drawn frame by frame by [webgpu-video-pipeline](https://github.com/DavidVeksler/webgpu-video-pipeline), checked out next to this repository.

| Part | File |
| --- | --- |
| Camera and timeline | `src/film.js` (included only by `vite build --mode film`) |
| Hooks for the renderer | end of `src/main.js` |
| Scenes, size, frame rate | `scripts/film/film.json` |
| Titles, drawn from the page's own type | `scripts/film/titles.mjs` |
| Join, titles, song | `scripts/film/assemble.mjs` |

Working files go to `F:\FilmWork\puttin-on-the-ritz\demo`, the final to `F:\Films\puttin-on-the-ritz\demo`.

```sh
W=F:/FilmWork/puttin-on-the-ritz/demo
G=../webgpu-video-pipeline/bin/gpu-video.mjs
npx vite build --mode film --outDir $W/site --emptyOutDir
node $G doctor --film scripts/film/film.json --gpu amd
node $G look --film scripts/film/film.json --workers amd:1
node $G render --film scripts/film/film.json --workers amd:3   # add --restart after a change to the page
node $G check --film scripts/film/film.json
node scripts/film/titles.mjs $W/site $W/titles
node scripts/film/assemble.mjs $W "../music-local/outputs/ritz-1929/Ritz - Live Room.wav" $W/film.mp4
```

Each frame is 16 pictures averaged: twice the size each way, and four of those moved by part of a pixel (`smoother` in `src/film.js`). They are averaged after tone mapping, since the lamp strips are several times brighter than white and stay stepped when averaged before it. The blur behind a close-up reads 96 points a picture, not 28.

The first look reaches the front mark after 13 seconds (`LEAD`), so the last one walks off as the song ends. A change of cast size or of `beat` needs new scene lengths in `film.json` and new times in `assemble.mjs`. The film plays the show once from an empty stage. The site loops.

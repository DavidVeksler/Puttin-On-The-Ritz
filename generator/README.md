# Character generator

One line of description becomes a dressed, rigged character with four levels of detail. The runway's cast came from this code. The [finishing stage](../pipeline/README.md) then fits the face maps, eyes and hair you see in the show.

```sh
python tools/new_person.py marta --who "a Portuguese woman, 41 years old, dark brown hair, green-brown eyes, olive skin" --sex female --age 41 --ancestry caucasian
node tools/to_pipeline.mjs marta --cut bob
```

| Step | Code | What happens | Needs |
| --- | --- | --- | --- |
| `pictures` | [person_pictures.py](tools/person_pictures.py) | Krea 2 Turbo draws contact sheets until one shows the same invented person from the front, both three-quarter views and the back. Face landmarks decide, not taste | GPU, Forge |
| `head` | [new_person.py](tools/new_person.py) calls [charbaby](https://github.com/directed-games/charbaby) | A MakeHuman head is fitted to the pictures and its skin color is solved with the light taken out | GPU, charbaby |
| `import` | [import_face.py](tools/import_face.py), [face_looks.py](tools/face_looks.py) | The head, blink, smile, brows and color map become a small face source in `assets/human-faces/` | CPU |
| `entry` | [person_entry.py](tools/person_entry.py) | Iris, brow, hair and skin colors are read from the pictures. Haircut, outfit, height and build are chosen unless you give them | CPU |
| `body` | [build.ps1](build.ps1) | Sculpted anatomy, pose, clothes, hair, lashes, baked shade, skin maps, levels of detail, packing | CPU, Blender 4.5 |

charbaby is a separate MIT project by other authors. It is called, not included. Everything else in the table is in this folder.

## Start without a GPU

The `body` step rebuilds any of the bundled people from the data here. It needs no GPU and no model weights.

1. Install [Blender 4.5 LTS](https://www.blender.org/download/lts/4-5/), [PowerShell 7](https://github.com/PowerShell/PowerShell), Node 22.12 or newer, Python 3.11 or newer and [KTX-Software](https://github.com/KhronosGroup/KTX-Software/releases) with `toktx` on PATH. Set `BLENDER` if Blender is not in its standard Windows folder.
2. Work in this directory:

```sh
npm ci
python -m pip install -r requirements.txt
npm run check
pwsh build.ps1 -Only callum
```

The first run downloads about 375 MB of CC0 sources (the Blender Studio base meshes, MPFB2 and the MakeHuman asset pack), checks their SHA-256 hashes and keeps them in `cache/`. MPFB2 goes into a private Blender profile there, so your own Blender setup stays as it is. The model lands in `out/public/models/humans/` and its maps in `out/public/textures/humans/`.

`build.ps1 -Only a,b` builds several people. `-SkipSkin` keeps the maps. `-Foundation` is needed after a change to a body's `base`, `height`, `sculpt`, `macro` or `targets`. All settings of a person are one entry in [human-characters.json](assets/human-characters.json).

## Set up picture and head generation

These two steps were developed on Windows 11 with a 32 GB AMD Radeon AI PRO R9700. charbaby's own documentation describes NVIDIA cards. Smaller cards are untested here.

**Forge.** Run a [Stable Diffusion WebUI Forge](https://github.com/Haoming02/sd-webui-forge-classic) that supports Krea 2, started with `--api`, with [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo), its Qwen image VAE and the Qwen3-VL 4B text encoder installed. Read the [Krea 2 license](https://www.krea.ai/krea-2-licensing) first.

**charbaby.** Follow its README, at the commit used here:

```sh
git clone https://github.com/directed-games/charbaby.git
git -C charbaby checkout cc93f6225e5e929a9e40f76e92c49c9fb28e04a9
```

- It needs its own Blender 5.3 with the MPFB2 extension, and in that the MakeHuman packs `makehuman_system_assets`, `faceunits01` and `visemes02`. Without the last two a head has no blink, and the run stops.
- Add `peft` and `bitsandbytes` to its Python environment.
- Building its optional Rust library makes the skin step much faster.
- Download the models into the Hugging Face cache beforehand, about 48 GB:

| Model | Files | Revision | License |
| --- | --- | --- | --- |
| [Qwen/Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) | `transformer/*`, `vae/*`, `model_index.json` | `d3968ef930e841f4c73640fb8afa3b306a78167e` | Apache-2.0 |
| [huawei-bayerlab/marigold-v2-0](https://huggingface.co/huawei-bayerlab/marigold-v2-0) | `albedo/*`, `qwen_text_embeddings/*albedo*` | `cdf9810fb690886391a63aec012b5f501064fb0d` | Apache-2.0 |
| [prs-eth/marigold-normals-v1-1](https://huggingface.co/prs-eth/marigold-normals-v1-1) | `*.fp16.safetensors` and the configs | `09cfdd258cb281fa006cf1afcd2284376d16687d` | OpenRAIL++-M |
| [prs-eth/marigold-iid-appearance-v1-1](https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1) | `*.fp16.safetensors` and the configs | `e7280a0a0fc5a0df0b36050882b3d8b77da22fd9` | OpenRAIL++-M |

The Marigold 2 files are PyTorch `.pt` files that charbaby loads without safe mode. Take them only from the official repository at that revision.

**Settings.** Everything outside this folder is named by environment variables:

| Variable | Meaning |
| --- | --- |
| `CHARBABY_DIR` | The charbaby checkout |
| `CHARBABY_PYTHON` | The Python of its environment (`.venv/Scripts/python.exe` or `.venv/bin/python`) |
| `CHARBABY_BLENDER` | Its Blender 5.3 |
| `CHARBABY_BLENDER_USER` | Optional: the profile folder in which that Blender has MPFB2 |
| `FORGE_URL` | Default `http://127.0.0.1:7860` |
| `KREA_CHECKPOINT`, `KREA_MODULES` | The names your Forge gives the checkpoint and its text encoder and VAE. A wrong name stops the run with the list of names it knows |

## Make a person

Run the command at the top of this page. `--height`, `--hair`, `--wear` and `--avoid` set what is otherwise chosen, and `--seed` draws another person from the same words.

Each step has its own check and stops the run when it fails. The usual failure is a head that does not match its pictures: try another `--seed`. After a repair, go on with `--from head` (or `import`, `entry`, `body`). If Forge and charbaby share a GPU, run `--to pictures`, stop Forge, then run `--from head`. The log is `cache/new-person-<id>.log`.

Measured on 2026-12-30 on a Ryzen 9 5950X with a Radeon AI PRO R9700, for the command at the top of this page:

| pictures | head | import and entry | body | finishing |
| --- | --- | --- | --- | --- |
| 5.0 min | 8.3 min | 5 s | 3.3 min | 1.2 min |

![The pictures and the finished model](example.webp)

The result is automatic and untouched. The hair still ends in steps at the temples and the baked shade shows a dark band on the neck. The [finishing tools](../pipeline/README.md#change-the-haircut) have passes for both.

Then finish the character. `to_pipeline.mjs` copies the model, maps and entry into the finishing stage and gives the person a haircut from [hair.py](../pipeline/tools/hair.py). In `../pipeline`, after its setup:

```sh
npm run example -- marta
```

The finished model and textures land in `../pipeline/out/export/`. `../pipeline/out/comparison.jpg` shows the person before and after finishing.

## Limits

- **Invented adults only.** Do not describe a real person or a celebrity. The scripts refuse an age under 18 and an entry with a child's body.
- **New people wear the bundled outfits.** The 22 garments in [human-wardrobe](assets/human-wardrobe/) were drawn on a mannequin, turned into solids with TRELLIS.2 and cut into cloth. The code that fits them to a body is here. The code that draws new ones is not.
- **The extra looks of the show are not made here.** Street clothes, the lifeguard's strand hair and cloth that swings with the walk come from the Concordia project. Their finished models are in [public/models](../public/models/humans/).
- **`cropped` and similar cuts of this stage are placeholders** for the finishing stage, which grows its own hair.
- Tested on Windows 11. Linux and macOS are untested.

## Files

| Path | Contents |
| --- | --- |
| `blender/` | Blender scripts: bodies, faces, hair, garments, cloth, poses |
| `tools/` | Pictures, face import, wrap, skin maps, packing, hand-off, `check.py` |
| `assets/human-characters.json` | One entry a person |
| `assets/human-faces/` | Eleven generated heads with the prompt, seeds and model revisions behind each (`source.json`) |
| `assets/human-wardrobe/` | Fitted garments and what each one is |
| `cache/`, `out/` | Downloads, intermediate files and results. Ignored by Git |

## Sources and licenses

The code is MIT under the [repository license](../LICENSE), adapted from Concordia Space Habitat revision `31f3b3df0b056f8aaa2e8545336b23703311722e`.

- **Anatomy:** [Blender Studio Human Base Meshes 1.4.1](https://www.blender.org/download/demo-files/#assets), CC0.
- **Topology, rig, shape targets, skin photographs:** [MakeHuman](https://static.makehumancommunity.org/) through [MPFB2](https://github.com/makehumancommunity/mpfb2), assets CC0. MPFB2's code is GPL-3 and is downloaded as a build tool. None of it is in this repository.
- **Heads:** [charbaby](https://github.com/directed-games/charbaby), MIT.
- **Models behind the bundled heads and garments:** Krea 2 Turbo (Krea 2 Community License), Marigold and Marigold 2, Qwen-Image-Edit, TRELLIS.2. Only their outputs are here, never weights. The terms as read on 2026-12-22 are in [human-sources.json](assets/human-sources.json).

These licenses are the authors' own statements. Check them before a commercial release.

/** The new finish: shared parts put on a figure by rule. It holds no person's name and no number of one person. */
import * as THREE from 'three';
import { bodyOf, type HeroHuman } from '../baseline/src/humans/hero';
import type { HeadPlace } from './place';
import { wearFace } from './skin';
import { cutHair, type Cut } from './hair-cut';
import { bakeOpen } from './open-sky';
import { openEyes, type Look } from './eyes';
export interface Tools { texture(url: string): Promise<THREE.Texture>; json(url: string): Promise<any>; renderer: THREE.WebGLRenderer; look: Look }
/** `look` names the parts to renew, joined by +: face, eyes, hair. `new` is all of them. */
export async function renew(human: HeroHuman, place: HeadPlace, look: string, tools: Tools): Promise<void> {
  const parts = look === 'new' ? ['face', 'eyes', 'hair'] : look.split('+'), who = bodyOf(human.id), wears = await tools.json('/people/people.json') as Record<string, { cut: string }>, own = (name: string) => tools.texture(`/out/${who}/${name}.ktx2`);
  const lean = parts.includes('lean') ? '-shared' : '';
  if (lean && who !== (await tools.json(`/out/${who}/tint.json`)).body) {
    // One body skin for everybody of a kind: the colour is a tint, so a person brings only a face.
    const { body, tint } = await tools.json(`/out/${who}/tint.json`) as { body: string; tint: number[] }, map = (kind: string) => tools.texture(`/baseline/public/textures/humans/${body}-${kind}.ktx2`), skin = human.materials.skin;
    [skin.map, skin.normalMap] = await Promise.all([map('color'), map('normal')]); skin.map.anisotropy = skin.normalMap.anisotropy = 8; skin.color.setRGB(tint[0], tint[1], tint[2]);
    const mask = await map('mask'); mask.anisotropy = 8; (skin.userData.uniforms as { uMask: { value: THREE.Texture } }).uMask.value = mask;
  }
  if (parts.includes('face')) wearFace(human.materials.skin, await own('face-color' + lean), await own('face-detail' + lean));
  if (parts.includes('eyes')) openEyes(human, place, await tools.json(`/out/${who}/lids.json`), (await tools.json(`/out/${who}/look.json`)).brow, tools.look);
  if (parts.includes('hair')) {
    // `hair` is the person's own cut; `hair=<name>` any other, to see that every cut fits every head
    const cut = await tools.json(`/out/shared/${parts.find(x => x.startsWith('hair='))?.slice(5) ?? (wears[human.id] ?? wears[who]).cut}.json`) as Cut;
    cutHair(human, place, cut, await tools.json(`/out/${who}/skull.json`), await tools.texture(`/out/shared/${cut.sheet}.ktx2`));
  }
  if (parts.includes('hair')) for (const level of [0, 1, 2, 3]) bakeOpen(tools.renderer, human, place, true, level);
}

/** A person's own 1024 px face laid over the shared body skin. One rule for everybody. */
import * as THREE from 'three';
import BOX from '../tools/face_box.json';

/** Head tile of the body atlas (Concordia scripts/assets/humans/skin.py TILES): pixels x 2048..3072 of 3072 hold u 0.636..1, the full height v 0.825..0.145. */
const FACE_PARS = /* glsl */`
uniform sampler2D uFace, uFaceDetail;
uniform float uPore;
vec2 faceUv() {
  vec2 source = vec2( 0.636 + ( vMapUv.x * 3.0 - 2.0 ) * 0.364, 0.825 - vMapUv.y * 0.68 );
  return vec2( ( source.x - ${BOX.box[0].toFixed(5)} ) / ${(BOX.box[1] - BOX.box[0]).toFixed(5)}, ( ${BOX.box[3].toFixed(5)} - source.y ) / ${(BOX.box[3] - BOX.box[2]).toFixed(5)} );
}
float faceShare = 0.0;
vec3 faceRelief = vec3( 0.47, 0.5, 0.5 );`;

export function wearFace(material: THREE.MeshStandardMaterial, face: THREE.Texture, detail: THREE.Texture): void {
  for (const t of [face, detail]) { t.anisotropy = 8; t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; }
  const before = material.onBeforeCompile, uniforms = { uFace: { value: face }, uFaceDetail: { value: detail }, uPore: { value: 1.9 } };
  material.onBeforeCompile = (shader, renderer) => {
    before.call(material, shader, renderer); Object.assign(shader.uniforms, uniforms);
    const swap = (from: string, to: string): void => { if (!shader.fragmentShader.includes(from)) throw new Error(`Face: the skin shader has no ${from}`); shader.fragmentShader = shader.fragmentShader.replace(from, to); };
    swap('void main() {', `${FACE_PARS}\nvoid main() {`);
    swap('#include <map_fragment>', /* glsl */`#include <map_fragment>
      {
        vec2 at = faceUv(), inside = step( abs( at - 0.5 ), vec2( 0.499 ) );
        vec4 own = texture2D( uFace, at );
        faceShare = own.a * inside.x * inside.y;
        faceRelief = texture2D( uFaceDetail, at ).rgb;
        diffuseColor.rgb = mix( diffuseColor.rgb, own.rgb, faceShare );
      }`);
    swap('float roughnessFactor = skinMask.r;', 'skinMask.r = mix( skinMask.r, faceRelief.b, faceShare );\nfloat roughnessFactor = skinMask.r;');
    swap('vec2 slope = (', '// the picture\'s own relief under the pores, which are as deep as on a real cheek\nrelief.xy += faceShare * ( faceRelief.rg * 2.0 - 1.0 ) * 1.0;\nvec2 slope = mix( 1.0, uPore, onHead ) * (');
  };
  material.customProgramCacheKey = () => 'human-skin-face-v1'; material.needsUpdate = true;
}

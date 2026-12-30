/**
 * The materials of the hero humans (docs/specs/human-characters-spec.md sections 5 to 8): skin, eyes, hair, cloth, lashes and the tear line.
 * All are MeshStandardMaterial with the light loop's direct term replaced, so every light, shadow, probe and fog of the scene reaches them as it does the rest.
 *
 * Baked per vertex (scripts/assets/blender/human_build.py): `bake` (skin: open sky, thickness, curvature; cloth: open sky, distance to the next seam, waistband,
 * distance to the hem; cropped hair: height of the shell, edge, length) and `uv1`, the mean open direction as an octahedral pair. Together they say how much of a light
 * from any direction reaches the point, so a chin shades its neck and an arm its side with shadow maps off.
 */
import * as THREE from 'three';

let humanEnvironment: THREE.Texture | null = null;
/** Supplies the interior probe to every later human material before it can be compiled; map identity may change without changing the program key. */
export function setHumanEnvironment(environment: THREE.Texture | null): void { humanEnvironment = environment; }

type Shader = THREE.WebGLProgramParametersWithUniforms;
export interface SharedMaps { micro: THREE.Texture; eye: THREE.Texture; strands: THREE.Texture; weave: THREE.Texture; folds: THREE.Texture; /** Only for somebody in printed cloth (`look.cloth.print`). */ print?: THREE.Texture }
export interface SkinMaps { color: THREE.Texture; normal: THREE.Texture; mask: THREE.Texture; /** The person's own face over a body skin that is shared, and what that skin is multiplied by to be theirs (docs/specs/person-finish-spec.md). */ own?: { face: THREE.Texture; detail: THREE.Texture; tint: readonly number[]; /** The colour of their hair at the root: the hair painted on the shared scalp is somebody else's. */ roots: THREE.ColorRepresentation } }
/** Experiment switches of the bench: each part of the shading can be taken out to see what it does. */
export interface SkinMode { scatter: number; micro: number; lobes: number; bake: number; normal: number }
export const FULL_SKIN: SkinMode = { scatter: 1, micro: 1, lobes: 1, bake: 1, normal: 1 };

/** Decorates a finished material for the place it stands in (cloud shadows, light turned by ring angle). The bench passes none. */
export type Finish = (material: THREE.MeshStandardMaterial) => void;

// ---------------------------------------------------------------- light that was baked

const BAKE_VERTEX_PARS = /* glsl */`
attribute vec4 bake;
attribute vec2 uv1;
varying vec4 vBake;
varying vec3 vOpen;
vec3 octDecode( vec2 e ) {
  e = e * 2.0 - 1.0;
  vec3 v = vec3( e, 1.0 - abs( e.x ) - abs( e.y ) );
  if ( v.z < 0.0 ) v.xy = ( 1.0 - abs( v.yx ) ) * vec2( v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0 );
  return normalize( v );
}`;
const BAKE_VERTEX = /* glsl */`
vBake = bake;
{
  vec4 open4 = vec4( octDecode( uv1 ), 0.0 );
  #ifdef USE_SKINNING
    open4 = skinMatrix * open4;
  #endif
  vOpen = normalMatrix * open4.xyz;
}`;
const BAKE_FRAGMENT_PARS = /* glsl */`
varying vec4 vBake;
varying vec3 vOpen;
uniform float uBakeAmount;
float openSky = 1.0;
/** How much of a light in direction L reaches the point: the open cone has the solid angle of the baked sky. */
/** The mean open direction; in a fold the corners of a triangle may look opposite ways and cancel out. */
vec3 openWay() { return vOpen / max( length( vOpen ), 1e-3 ); }
float openTo( vec3 L ) {
  float edge = sqrt( clamp( 1.0 - openSky, 0.0, 1.0 ) );
  float seen = smoothstep( edge - 0.34, edge + 0.16, dot( openWay(), L ) );
  return mix( 1.0, seen, uBakeAmount );
}`;

const DIRECT_ARGS = `const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal,
  const in PhysicalMaterial material, inout ReflectedLight reflectedLight`;
/** Cloth, hair and fibres: the standard light, shaded by the baked cone. `body` may add to or replace it. */
const direct = (name: string, body: string): string => /* glsl */`
void ${name}( ${DIRECT_ARGS} ) {${body}}
#undef RE_Direct
#define RE_Direct ${name}`;
const STANDARD_BODY = /* glsl */`
  IncidentLight seen = directLight;
  seen.color *= openTo( directLight.direction );
  RE_Direct_Physical( seen, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );`;
/** Sky and probe light after the loop: occluded, and redder where skin passes it on. */
const ambient = (tint: string): string => /* glsl */`
#include <aomap_fragment>
{
  float ao = mix( 1.0, openSky, uBakeAmount );
  float nv = saturate( dot( normal, normalize( vViewPosition ) ) );
  reflectedLight.indirectDiffuse *= pow( vec3( ao ), ${tint} );
  reflectedLight.indirectSpecular *= saturate( pow( nv + ao, exp2( -16.0 * material.roughness - 1.0 ) ) - 1.0 + ao ) * mix( 1.0, saturate( ao * 1.6 ), 0.8 );
}`;

// ---------------------------------------------------------------- water on somebody

/**
 * Wet skin, cloth and hair (`setWet`). uWet: the water's height in the figure's own metres, and how far the wet has climbed, 0 dry, 1 over the head. Out of the water a film and fine drops lie on
 * what is wet; under it neither shows. At 0 nothing here runs.
 */
const WET_PARS = /* glsl */`
uniform vec2 uWet;
varying vec3 vFigure;
float wetHere = 0.0, wetFilm = 0.0;      // how wet, and how much water lies on it in the air
vec3 wetHash( vec2 p ) { vec3 q = fract( vec3( p.xyx ) * vec3( 0.1031, 0.1030, 0.0973 ) ); q += dot( q, q.yxz + 33.33 ); return fract( ( q.xxy + q.yzz ) * q.zyx ); }
float wetNoise( vec2 p ) {
  vec2 i = floor( p ), f = fract( p ); f = f * f * ( 3.0 - 2.0 * f );
  return mix( mix( wetHash( i ).x, wetHash( i + vec2( 1, 0 ) ).x, f.x ), mix( wetHash( i + vec2( 0, 1 ) ).x, wetHash( i + vec2( 1, 1 ) ).x, f.x ), f.y );
}
void wetFind() {
  float ragged = 0.09 * ( wetNoise( vec2( atan( vFigure.x, vFigure.z ) * 7.0 + vFigure.x * 22.0, vFigure.y * 5.0 ) ) - 0.5 );
  float reach = uWet.x + 0.04 + 2.3 * uWet.y * uWet.y;
  wetHere = ( 1.0 - smoothstep( reach - 0.10, reach, vFigure.y + ragged ) ) * min( 1.0, uWet.y * 5.0 );
  wetFilm = wetHere * smoothstep( -0.006, 0.006, vFigure.y - uWet.x );
}
/** Drops on a surface whose coordinates are millimetres: slope in xy, cover in z. */
vec3 wetDrops( vec2 mm, float size, float share ) {
  vec2 at = mm / size, cell = floor( at );
  float px = length( fwidth( mm ) );
  vec3 found = vec3( 0.0 );
  for ( int j = -1; j <= 1; j ++ ) for ( int i = -1; i <= 1; i ++ ) {
    vec2 c = cell + vec2( i, j );
    vec3 h = wetHash( c + size * 17.0 );
    if ( h.z > share ) continue;
    float r = 0.10 + 0.30 * fract( h.z * 37.7 ) * fract( h.z * 37.7 );
    vec2 d = at - c - 0.2 - 0.6 * h.xy;
    d.x += 0.10 * r * sin( 9.0 * h.x + 3.0 * d.y / r );
    float q = length( d ) / r;
    if ( q < 1.0 ) found = vec3( d / r * smoothstep( 0.0, 0.7, q ) * ( 1.0 - 0.5 * smoothstep( 0.8, 1.0, q ) ), smoothstep( 1.0, 0.8, q ) );
  }
  return found * ( 1.0 - smoothstep( 0.10 * size, 0.30 * size, px ) );
}`;

/** The hero stands in water up to `waterlineM` (metres in the figure's space, y up) and is wet by `wetness`: 0 dry, 1 wet all over, between them from the water upwards. */
export function setWet(hero: { materials: Partial<Record<string, THREE.Material>> }, waterlineM: number, wetness: number): void {
  for (const part of ['skin', 'cloth', 'hair', 'fibres']) (hero.materials[part]?.userData.uniforms?.uWet?.value as THREE.Vector2 | undefined)?.set(waterlineM, Math.min(1, Math.max(0, wetness)));
}
/** Sand sticks to the feet of whoever walks barefoot on a beach: 0 none, 1 as much as damp sand leaves. It lies thickest on the soles and is gone at the ankle. */
export function setSandy(hero: { materials: Partial<Record<string, THREE.Material>> }, amount: number): void {
  const sandy = hero.materials.skin?.userData.uniforms?.uSandy as { value: number } | undefined;
  if (sandy) sandy.value = amount;
}
export const dry = (): { value: THREE.Vector2 } => ({ value: new THREE.Vector2(0, 0) });

interface Patch { /** Can be wet: the material brings a uWet uniform. */ wet?: boolean; vertexPars?: string; /** After `transformed` is set, before shapes and bones. */ vertexMove?: string; vertexEnd?: string; pars?: string; replace: Record<string, string>; direct: string; tint: string; sky?: string }
function patch(shader: Shader, p: Patch): void {
  shader.vertexShader = shader.vertexShader
    .replace('#include <common>', `#include <common>\n${BAKE_VERTEX_PARS}\n${p.wet ? 'varying vec3 vFigure;' : ''}\n${p.vertexPars ?? ''}`)
    .replace('#include <begin_vertex>', `#include <begin_vertex>\n${p.vertexMove ?? ''}`)
    .replace('#include <project_vertex>', `${BAKE_VERTEX}\n#include <project_vertex>\n${p.wet ? 'vFigure = transformed;' : ''}\n${p.vertexEnd ?? ''}`);
  let f = shader.fragmentShader
    .replace('#include <common>', `#include <common>\n${BAKE_FRAGMENT_PARS}\n${p.wet ? WET_PARS : ''}\n${p.pars ?? ''}`)
    .replace('#include <lights_physical_pars_fragment>', `#include <lights_physical_pars_fragment>\n${p.direct}`)
    .replace('#include <aomap_fragment>', ambient(p.tint))
    // Nothing invalid reaches the bloom, which would spread it over the face.
    .replace('#include <opaque_fragment>', 'for ( int k = 0; k < 3; k ++ ) if ( ! ( outgoingLight[ k ] >= 0.0 && outgoingLight[ k ] < 24.0 ) ) outgoingLight[ k ] = outgoingLight[ k ] >= 24.0 ? 24.0 : 0.0;\n#include <opaque_fragment>')
    .replace('#include <map_fragment>', `openSky = ${p.sky ?? 'vBake.r'};\n${p.wet ? 'if ( uWet.y > 0.0 ) wetFind();' : ''}\n#include <map_fragment>`);
  for (const [from, to] of Object.entries(p.replace)) {
    if (!f.includes(from)) throw new Error(`Human material: the shader has no ${from}`);
    f = f.replace(from, to);
  }
  shader.fragmentShader = f;
}
function standard(name: string, parameters: THREE.MeshStandardMaterialParameters, finish: Finish | undefined, compile: (shader: Shader) => void, kind = name): THREE.MeshStandardMaterial {
  const material = new THREE.MeshStandardMaterial({ name: `Human / ${name}`, ...parameters });
  material.onBeforeCompile = compile;
  material.customProgramCacheKey = () => `human-${kind}-v1`;
  material.userData.authoredPbr = true;
  material.userData.character = true;
  material.envMap = humanEnvironment;
  material.userData.noAmbientOcclusion = true;
  finish?.(material);
  return material;
}

/** For materials of other files (hair.ts): the same construction with the direct term as [name, body]. */
export function attachHumanPatch(name: string, parameters: THREE.MeshStandardMaterialParameters, finish: Finish | undefined, uniforms: Record<string, THREE.IUniform>,
  p: Omit<Patch, 'direct'> & { direct: [string, string] }): THREE.MeshStandardMaterial {
  const material = standard(name, parameters, finish, shader => { Object.assign(shader.uniforms, uniforms); patch(shader, { ...p, direct: direct(...p.direct) }); });
  material.userData.uniforms = uniforms;
  return material;
}

// ---------------------------------------------------------------- skin

/** The atlas of scripts/assets/humans/skin.py in texels, and the size of a texel on the body and the head, over the 24 mm of the pore tile. */
const MICRO_SCALE = { body: 0.79 / 24, head: 0.32 / 24, width: 3072, height: 2048 };

const SKIN_PARS = /* glsl */`
uniform sampler2D uMask, uMicro;
uniform vec4 uSkin;            // scatter, micro relief, second lobe, normal map
uniform float uSandy; varying float vSole;   // sand on bare feet, and the height of the skin over the floor in the pose the model ships in
uniform float uCovered;        // 1 for a head with long hair over it
uniform float uUnder;          // skin of the body as closed in as this in the built pose lies under clothes, and is not drawn
vec4 skinMask = vec4( 0.5, 1.0, 0.4, 0.0 );
vec3 skinSmooth = vec3( 0.0, 0.0, 1.0 );
vec3 wetNormal = vec3( 0.0, 0.0, 1.0 );
float skinCurve = 0.0;         // how far the skin turns within a pixel: the wet rim of a lid, seen from some metres
// Distances red, green and blue light travel in skin, in metres (the widths of the measured diffusion profile's main terms).
const vec3 SKIN_TRAVEL = vec3( 0.0036, 0.0014, 0.0007 );
`;
const SKIN_DIRECT = /* glsl */`
  vec3 L = directLight.direction;
  float sun = openTo( L );
  // Light leaves the skin some millimetres from where it entered, so red is shaded by the broad form, blue by the fine relief.
  float fine = dot( geometryNormal, L ), broad = dot( skinSmooth, L );
  vec3 n = mix( vec3( fine ), vec3( broad ), vec3( 0.85, 0.45, 0.25 ) * uSkin.x );
  // On a curved surface it also reaches past the terminator, as far as the travel is long against the radius.
  float bend = max( ( vBake.b - 0.5 ) * 400.0, 0.0 ) + 6.0;
  vec3 wrap = clamp( SKIN_TRAVEL * bend * 2.2, 0.0, 0.55 ) * uSkin.x;
  vec3 lit = pow( saturate( ( n + wrap ) / ( 1.0 + wrap ) ), 1.0 + wrap );
  vec3 inside = lit * mix( vec3( sun ), pow( vec3( sun ), vec3( 0.62, 0.92, 1.0 ) ), uSkin.x );
  // Thin parts (ear, nostril, finger) let light through from behind. At a triangle's edge the thickness can be read a little below nothing.
  vec3 through = exp( -max( vBake.g, 0.0 ) * 0.03 / ( SKIN_TRAVEL * 1.15 ) ) * saturate( 0.25 - broad ) * 0.85 * uSkin.x * skinMask.b;
  reflectedLight.directDiffuse += ( inside + through * vec3( 1.0, 0.55, 0.42 ) * sqrt( sun ) ) * directLight.color * BRDF_Lambert( material.diffuseContribution );
  vec3 glance = saturate( fine ) * directLight.color * sun * skinMask.g;
  PhysicalMaterial sharp = material;
  sharp.roughness = max( material.roughness * 0.62, 0.18 + 0.6 * skinCurve );
  reflectedLight.directSpecular += glance * mix( BRDF_GGX( L, geometryViewDir, geometryNormal, material ), BRDF_GGX( L, geometryViewDir, geometryNormal, sharp ), 0.22 * uSkin.z );
  if ( wetFilm > 0.0 ) {
    // The film's own face: smoother than the skin under it, and it hangs over the pores.
    PhysicalMaterial water = material;
    water.roughness = max( 0.17, 0.8 * skinCurve ); water.specularColor = vec3( 0.021 );
    reflectedLight.directSpecular += saturate( dot( wetNormal, L ) ) * directLight.color * sun * wetFilm * min( BRDF_GGX( L, geometryViewDir, wetNormal, water ), vec3( 3.0 ) );
  }`;

/** The face map's place in the photograph the head tile was made from (left, right, top, bottom); the tile of skin.py holds u 0.636 to 1 and v 0.825 to 0.145 of it. */
const FACE_BOX = [0.7903, 0.9825, 0.3787, 0.5877];
const FACE_PARS = /* glsl */`
uniform sampler2D uFace, uFaceDetail;
uniform vec3 uRoots;
float faceShare = 0.0;
vec3 faceRelief = vec3( 0.5 );
vec2 faceUv( vec2 on ) {
  vec2 source = vec2( 0.636 + ( on.x * 3.0 - 2.0 ) * 0.364, 0.825 - on.y * 0.68 );
  return vec2( ( source.x - ${FACE_BOX[0].toFixed(5)} ) / ${(FACE_BOX[1] - FACE_BOX[0]).toFixed(5)}, ( ${FACE_BOX[3].toFixed(5)} - source.y ) / ${(FACE_BOX[3] - FACE_BOX[2]).toFixed(5)} );
}`;
const FACE_COLOR = /* glsl */`#include <map_fragment>
{
  vec2 at = faceUv( vMapUv ), inside = step( abs( at - 0.5 ), vec2( 0.499 ) );
  vec4 own = texture2D( uFace, at );
  // The shared scalp has short hair painted on it, told by its roughness (skin.py: scalp from 0.80, a rough beard up to 0.75): it takes this person's colour.
  // The dark fringe of the painting reaches a little further than its roughness: a coarser level takes that in.
  float painted = step( 0.6667, vMapUv.x ) * smoothstep( 0.52, 0.60, textureLod( uMask, vMapUv, 3.6 ).r );
  if ( painted > 0.0 ) {
    // Hair does not begin at a line. Read from a coarser level the painted patch fades towards its edge, and there single strokes stand on skin.
    vec2 texel = vec2( 1.0 / 3072.0, 1.0 / 2048.0 );
    float here = textureLod( uMask, vMapUv, 4.0 ).r, deep = smoothstep( 0.62, 0.79, here );
    // The skin between them is that of a centimetre further out, away from the hair.
    vec2 rise = vec2( textureLod( uMask, vMapUv + vec2( 20.0, 0.0 ) * texel, 5.0 ).r, textureLod( uMask, vMapUv + vec2( 0.0, 20.0 ) * texel, 5.0 ).r ) - textureLod( uMask, vMapUv, 5.0 ).r;
    vec3 bare = textureLod( map, vMapUv - rise / max( length( rise ), 1e-4 ) * 34.0 * texel, 3.0 ).rgb * diffuse;
    // Strokes 0.3 mm wide and 3 mm long, combed back and down.
    vec2 mm = vMapUv * vec2( 960.0, 640.0 ), comb = vec2( mm.x * 0.94 - mm.y * 0.34, mm.x * 0.34 + mm.y * 0.94 );
    float stroke = 0.65 * wetNoise( comb * vec2( 0.55, 3.4 ) ) + 0.35 * wetNoise( comb * vec2( 1.1, 7.3 ) + 17.0 ), fine = 1.0 - smoothstep( 0.35, 1.1, length( fwidth( comb ) ) * 3.4 );
    float cover = mix( deep, smoothstep( -0.12, 0.18, deep * 1.2 - stroke ), fine );
    vec3 hair = uRoots * mix( 0.75, 1.1, smoothstep( 0.02, 0.12, dot( diffuseColor.rgb, vec3( 0.2126, 0.7152, 0.0722 ) ) ) );
    diffuseColor.rgb = mix( diffuseColor.rgb, mix( bare, hair, cover ), painted );
  }
  // The picture lies on its side: across it runs the way from ear to ear. At the temples it has its sitter's own sideburns, where the shared skin is clean.
  float temple = ( 1.0 - smoothstep( 0.13, 0.21, min( at.y, 1.0 - at.y ) ) ) * ( 1.0 - smoothstep( 0.34, 0.46, at.x ) );
  faceShare = own.a * inside.x * inside.y * ( 1.0 - temple );
  faceRelief = texture2D( uFaceDetail, at ).rgb;
  diffuseColor.rgb = mix( diffuseColor.rgb, own.rgb, faceShare );
}`;

export function skinMaterial(maps: SkinMaps, shared: SharedMaps, mode: SkinMode = FULL_SKIN, finish?: Finish): THREE.MeshStandardMaterial {
  const uniforms = { uWet: dry(), uMask: { value: maps.mask }, uMicro: { value: shared.micro }, uUnder: { value: 0 }, uSandy: { value: 0 }, uCovered: { value: 0 }, uSkin: { value: new THREE.Vector4(mode.scatter, mode.micro, mode.lobes, mode.normal) }, uBakeAmount: { value: mode.bake } };
  const { own } = maps, face = own ? { uFace: { value: own.face }, uFaceDetail: { value: own.detail }, uRoots: { value: new THREE.Color(own.roots) } } : {};
  if (own) for (const map of [own.face, own.detail]) map.wrapS = map.wrapT = THREE.ClampToEdgeWrapping;
  const material = standard('skin', { map: maps.color, normalMap: maps.normal, roughness: 1, envMapIntensity: 0.55 }, finish, shader => {
    Object.assign(shader.uniforms, uniforms, face);
    patch(shader, {
      wet: true, vertexPars: 'varying float vSole;', vertexMove: 'vSole = position.y;', pars: own ? SKIN_PARS + FACE_PARS : SKIN_PARS, direct: direct('RE_Direct_Skin', SKIN_DIRECT), tint: 'mix( vec3( 1.0 ), vec3( 0.80, 0.97, 1.04 ), uSkin.x )',
      replace: {
        ...(own ? { '#include <map_fragment>': FACE_COLOR } : {}),
        '#include <roughnessmap_fragment>': `skinMask = texture2D( uMask, vMapUv );\n${own ? 'skinMask.r = mix( skinMask.r, faceRelief.b, faceShare );\n' : ''}float roughnessFactor = skinMask.r;`,
        '#include <normal_fragment_maps>': /* glsl */`
          skinSmooth = normal;
          skinCurve = min( 1.0, length( fwidth( normal ) ) );
          vec3 relief = texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0;
          float onHead = step( ${(2048 / 3072).toFixed(5)}, vMapUv.x );
          vec2 poreUv = vMapUv * vec2( ${MICRO_SCALE.width}.0, ${MICRO_SCALE.height}.0 ) * mix( ${MICRO_SCALE.body.toFixed(5)}, ${MICRO_SCALE.head.toFixed(5)}, onHead );
          vec3 pore = texture2D( uMicro, poreUv ).xyz;
          // The tile stores slope times 2.2; nails have none, the body's skin is coarser than the face's.
          ${own ? '// the picture\'s own relief under the pores, which are as deep as on a real cheek\n          relief.xy += faceShare * ( faceRelief.rg * 2.0 - 1.0 );' : ''}
          vec2 slope = ${own ? 'mix( 1.0, 1.9, onHead ) * ' : ''}( pore.xy * 2.0 - 1.0 ) * 0.5 * mix( 0.62, 0.50, onHead ) * uSkin.y * ( 1.0 - skinMask.a );
          normal = normalize( tbn * vec3( ( relief.xy * 1.35 * uSkin.w + slope ) * vec2( 1.0, -1.0 ), relief.z ) );
          // Pores too small for a pixel still spread the highlight.
          float lost = saturate( ( length( fwidth( poreUv ) ) * 512.0 - 1.5 ) / 12.0 );
          roughnessFactor = min( 1.0, sqrt( roughnessFactor * roughnessFactor + 0.7 * skinCurve * skinCurve ) + 0.05 * lost * uSkin.y );
          // Under long hair the skin has no film and no drops of its own: they would flash between the strands. The map's roughness tells where the roots are (skin.py: face up to 0.56, scalp from 0.75).
          float covered = uCovered * onHead * smoothstep( 0.58, 0.74, skinMask.r );
          wetFilm *= 1.0 - covered;
          if ( wetHere > 0.0 ) {
            vec2 mm = poreUv * 24.0;
            // Water fills the pores: the skin darkens a little, warms, and shines evenly; what runs down it is thicker in streaks.
            float run = wetNoise( vec2( mm.x * 0.16, mm.y * 0.035 ) + 3.0 );
            vec3 drop = wetDrops( mm, 6.5, 0.55 ) + 0.6 * wetDrops( mm + 41.0, 2.4, 0.42 );
            vec3 film = normalize( mix( normal, skinSmooth, 0.7 ) );
            wetNormal = normalize( film + tbn * vec3( drop.xy * vec2( 0.55, -0.55 ), 0.0 ) );
            normal = normalize( mix( normal, wetNormal, 0.75 * wetFilm ) );
            diffuseColor.rgb = mix( diffuseColor.rgb, pow( diffuseColor.rgb, vec3( 1.10, 1.16, 1.18 ) ) * 0.86, wetHere );
            diffuseColor.rgb *= 1.0 - 0.10 * wetFilm * min( 1.0, drop.z );
            roughnessFactor = mix( roughnessFactor, mix( 0.40, 0.27, run ), wetHere * 0.85 * ( 1.0 - covered ) );
            wetFilm *= ( 0.35 + 0.65 * run + 0.6 * min( 1.0, drop.z ) );
          }
          if ( uSandy > 0.0 && vSole < 0.09 && onHead < 0.5 ) {
            // Damp sand on the soles and up the sides of the feet, in grains and in patches that thin out upwards.
            vec2 mm = poreUv * 24.0;
            float patches = wetNoise( mm / 13.0 ), much = uSandy * ( 1.0 - smoothstep( 0.004, 0.030 + 0.055 * patches * patches, vSole ) );
            float px = length( fwidth( mm ) ), grains = mix( wetNoise( mm / 0.55 ) * 0.6 + wetNoise( mm / 1.3 + 9.0 ) * 0.4, 0.5, smoothstep( 0.4, 1.4, px ) );
            float sand = smoothstep( 0.0, 0.10 + 0.25 * smoothstep( 0.4, 1.4, px ), much * 0.72 - grains + 0.10 );
            vec3 tone = mix( vec3( 0.105, 0.078, 0.052 ), vec3( 0.330, 0.265, 0.185 ), wetHash( floor( mm / 0.6 ) ).x );
            diffuseColor.rgb = mix( diffuseColor.rgb, mix( tone, vec3( 0.205, 0.160, 0.110 ), smoothstep( 0.3, 1.0, px ) ), sand * 0.88 );
            roughnessFactor = mix( roughnessFactor, 0.88, sand );
            wetFilm *= 1.0 - sand;
          }`,
        '#include <lights_physical_fragment>': '#include <lights_physical_fragment>\nif ( onHead < 0.5 && vBake.r < uUnder ) discard;\nmaterial.specularColor = material.specularColorBlended = vec3( 0.028 );'
      }
    });
  }, own ? 'skin-face' : 'skin');
  if (own) material.color.setRGB(own.tint[0], own.tint[1], own.tint[2]);
  material.userData.uniforms = uniforms;
  return material;
}

// ---------------------------------------------------------------- eyes

/** The lids' edges over each eye, as y = a + b x + c x^2 in eye radii, with the lids at 0, and what a whole blink adds to them. */
export interface LidLines { /** The blink weight at which the lids are as open as in the person's picture. */ rest: number; up: number[][]; upShut: number[][]; low: number[][]; lowShut: number[][] }
/** What the lids shade follows them down: `blink` is the weight of the shape. */
export function setLids(eyes: THREE.Material, lids: LidLines, blink: number): void {
  const { uLidUp, uLidLow } = eyes.userData.uniforms as { uLidUp: { value: THREE.Vector3[] }; uLidLow: { value: THREE.Vector3[] } };
  for (const side of [0, 1]) for (const k of [0, 1, 2] as const) {
    uLidUp.value[side].setComponent(k, lids.up[side][k] + blink * lids.upShut[side][k]);
    uLidLow.value[side].setComponent(k, lids.low[side][k] + blink * lids.lowShut[side][k]);
  }
}
const LID_PARS = 'uniform vec3 uLidUp[ 2 ], uLidLow[ 2 ];\nfloat lidShade = 1.0, eyeDome = 0.0;\n';
/** Shade under the upper lid and a little over the lower one. */
const LID_SHADE = /* glsl */`{
    vec3 u = vBall.x < 0.5 ? uLidUp[ 0 ] : uLidUp[ 1 ], d = vBall.x < 0.5 ? uLidLow[ 0 ] : uLidLow[ 1 ];
    float over = u.x + u.y * ball.x + u.z * ball.x * ball.x - ball.y, under = ball.y - d.x - d.y * ball.x - d.z * ball.x * ball.x;
    lidShade = mix( 0.42, 1.0, smoothstep( -0.02, 0.30, over ) ) * mix( 0.62, 1.0, smoothstep( 0.0, 0.16, under ) );
  }
  ball = transpose(`;
/** The bright sky about a light, or its shade, mirrored in the cornea: some degrees wide, so it is there from any distance a face is seen from. */
const EYE_GLINT = /* glsl */`
  float glint = dot( reflect( -geometryViewDir, geometryNormal ), directLight.direction );
  reflectedLight.directSpecular += smoothstep( 0.974, 0.982, glint ) * eyeDome * directLight.color * sun * 0.75;`;

export interface EyeLook { iris: THREE.ColorRepresentation; rim: THREE.ColorRepresentation; white: THREE.ColorRepresentation; /** Pink flesh in the inner corner, 0 to 1; the build closes the corner for `eyeCorners`. */ corner?: number }
const EYE_PARS = /* glsl */`
uniform sampler2D uEyeMap;
uniform mat3 uEyeFrame;         // the eye's own axes (x to the figure's left, y up, z forward) in the figure's
uniform vec4 uGaze;             // yaw and pitch of the left and the right eye
uniform vec3 uIris, uIrisRim, uWhite;
uniform float uPupil, uCorner;
uniform mat3 normalMatrix;
varying vec3 vFigureView;
varying vec2 vBall;
vec3 eyeDeep = vec3( 0.0, 0.0, 1.0 );
float eyeIris = 0.0, eyePixel = 0.0;
mat3 gazeFrame( vec2 g ) {
  float cy = cos( g.x ), sy = sin( g.x ), cp = cos( g.y ), sp = sin( g.y );
  return mat3( cy, 0.0, -sy, 0.0, 1.0, 0.0, sy, 0.0, cy ) * mat3( 1.0, 0.0, 0.0, 0.0, cp, -sp, 0.0, sp, cp );
}
const float IRIS = 0.487;       // radius of the iris over the radius of the eye
`;
const EYE_SURFACE = /* glsl */`
  float ang = ( 1.0 - vBall.y ) * 1.91986, round_ = vBall.x * 4.0 * PI;
  mat3 turn = uEyeFrame * gazeFrame( vBall.x < 0.5 ? uGaze.xy : uGaze.zw );
  vec3 ball = vec3( sin( ang ) * cos( round_ ), sin( ang ) * sin( round_ ), cos( ang ) );
  ball = transpose( gazeFrame( vBall.x < 0.5 ? uGaze.xy : uGaze.zw ) ) * ball;
  vec3 look = normalize( transpose( turn ) * vFigureView );
  float reach = length( ball.xy ) / IRIS;
  float front = step( 0.0, ball.z );
  float dome = ( 1.0 - smoothstep( 0.90, 1.16, reach ) ) * front;
  // The cornea is a smaller sphere set into the eye: its normal turns faster than the ball's.
  vec3 wet = normalize( mix( ball, normalize( vec3( ball.xy * 1.52, sqrt( max( 0.04, 1.0 - dot( ball.xy, ball.xy ) * 2.31 ) ) ) ), dome ) );
  vec3 bent = refract( -look, wet, 1.0 / 1.376 );
  vec3 hit = ball + bent * ( ( 0.795 - ball.z ) / min( bent.z, -0.15 ) );
  float r = length( hit.xy ) / IRIS;
  float px = max( length( fwidth( ball.xy ) ) / IRIS, 1e-4 );
  eyePixel = px;
  eyeIris = ( 1.0 - smoothstep( 0.955 - px, 1.0 + px, reach ) ) * front;
  float depth = saturate( ( r - uPupil ) / ( 1.0 - uPupil ) );
  float lod = log2( max( 1.0, px * 512.0 / 6.2832 ) );
  vec3 fibre = textureLod( uEyeMap, vec2( fract( atan( hit.y, hit.x ) / ( 2.0 * PI ) ) * 0.498 + 0.001, depth * 0.96 + 0.02 ), lod ).rgb;
  vec3 iris = mix( uIris, uIrisRim, smoothstep( 0.45, 1.0, depth ) ) * ( 0.45 + 1.15 * fibre.r ) * ( 1.0 - 0.55 * fibre.g );
  iris = mix( iris, uIris * vec3( 1.55, 1.25, 0.9 ) * ( 0.6 + 0.8 * fibre.r ), fibre.b * 0.6 );
  iris *= 1.0 - 0.72 * smoothstep( 0.80, 1.0, r );
  iris *= smoothstep( uPupil - 0.035 - px, uPupil + 0.035 + px, r );
  float side = saturate( ( ang - 0.50 ) / 1.2 );
  vec3 vein = textureLod( uEyeMap, vec2( 0.501 + fract( round_ / ( 2.0 * PI ) ) * 0.498, saturate( ang / 1.5708 ) ), lod + 1.5 ).rgb;
  vec3 white = uWhite * ( 0.93 + 0.1 * vein.b ) * mix( vec3( 1.0 ), vec3( 0.97, 0.90, 0.78 ), vein.g * 0.35 );
  white *= mix( vec3( 1.0 ), vec3( 0.93, 0.42, 0.36 ), vein.r * ( 0.20 + 0.5 * side ) );
  white = mix( white, white * vec3( 0.98, 0.72, 0.66 ), smoothstep( 0.5, 1.0, side ) * 0.6 );
  white *= mix( vec3( 0.62, 0.60, 0.60 ), vec3( 1.0 ), smoothstep( 0.94, 1.12, reach ) );
  float nasal = cos( round_ ) * ( vBall.x < 0.5 ? -1.0 : 1.0 );
  white = mix( white, vec3( 0.50, 0.20, 0.165 ), uCorner * smoothstep( 0.82, 0.95, nasal ) * smoothstep( 0.72, 0.86, ang ) );
  diffuseColor.rgb = mix( white, iris, eyeIris );
  eyeDeep = normalize( normalMatrix * ( turn * mix( ball, normalize( vec3( -hit.xy * 1.1, 1.0 ) ), eyeIris ) ) );
  vec3 eyeWet = normalize( normalMatrix * ( turn * wet ) );`;
const EYE_DIRECT = /* glsl */`
  float sun = openTo( directLight.direction );
  float nd = dot( eyeDeep, directLight.direction );
  vec3 wrap = mix( vec3( 0.40, 0.26, 0.22 ), vec3( 0.10 ), eyeIris );
  // The cornea gathers light onto the far side of the iris.
  float lens = mix( 1.0, 1.35, eyeIris );
  reflectedLight.directDiffuse += saturate( ( nd + wrap ) / ( 1.0 + wrap ) ) * lens * sun * directLight.color * BRDF_Lambert( material.diffuseContribution );
  // From a few metres the sun's image is far smaller than a pixel: it lights its share of one, and does not burn it out.
  reflectedLight.directSpecular += saturate( dot( geometryNormal, directLight.direction ) ) * directLight.color * sun * min( BRDF_GGX( directLight.direction, geometryViewDir, geometryNormal, material ), vec3( mix( 24.0, 0.22, saturate( eyePixel * 1.8 ) ) ) );`;

export function eyeMaterial(look: EyeLook, shared: SharedMaps, finish?: Finish, lids?: LidLines): THREE.MeshStandardMaterial {
  const three = (): THREE.Vector3[] => [new THREE.Vector3(), new THREE.Vector3()];
  const uniforms = {
    uEyeMap: { value: shared.eye }, uEyeFrame: { value: new THREE.Matrix3() }, uGaze: { value: new THREE.Vector4() }, uPupil: { value: 0.34 },
    // What the lids covered while the light was baked is black there, and shows as a line under the eye when they move. Lids that are known shade the eye where they are.
    uBakeAmount: { value: lids ? 0.35 : 1 },
    uIris: { value: new THREE.Color(look.iris) }, uIrisRim: { value: new THREE.Color(look.rim) }, uWhite: { value: new THREE.Color(look.white) }, uCorner: { value: look.corner ?? 0 },
    ...(lids ? { uLidUp: { value: three() }, uLidLow: { value: three() } } : {})
  };
  const surface = lids ? EYE_SURFACE.replace('ball = transpose(', LID_SHADE).replace('diffuseColor.rgb = mix( white, iris, eyeIris );', 'white *= vec3( 0.92, 0.88, 0.85 ); eyeDome = dome;\n  diffuseColor.rgb = mix( white, iris * 1.15, eyeIris ) * lidShade;') : EYE_SURFACE;
  const material = standard('eye', { roughness: 0.07, envMapIntensity: 0.9 }, finish, shader => {
    Object.assign(shader.uniforms, uniforms);
    patch(shader, {
      vertexPars: 'varying vec3 vFigureView;\nvarying vec2 vBall;',
      vertexEnd: 'vBall = uv;\nvFigureView = transpose( mat3( modelViewMatrix ) ) * ( -mvPosition.xyz );',
      pars: lids ? LID_PARS + EYE_PARS : EYE_PARS, direct: direct('RE_Direct_Eye', lids ? EYE_DIRECT + EYE_GLINT : EYE_DIRECT), tint: 'vec3( 0.8, 1.0, 1.0 )',
      replace: { '#include <color_fragment>': surface, '#include <normal_fragment_maps>': 'normal = eyeWet;',
        // Where a pixel spans much of the cornea its reflections run together; left sharp they sparkle.
        '#include <roughnessmap_fragment>': 'float roughnessFactor = min( 0.55, sqrt( roughness * roughness + 0.16 * px * px ) );',
        '#include <lights_physical_fragment>': '#include <lights_physical_fragment>\nmaterial.specularColor = material.specularColorBlended = vec3( 0.027 );' }
    });
  }, lids ? 'eye-lids' : 'eye');
  material.userData.uniforms = uniforms;
  if (lids) setLids(material, lids, lids.rest);
  return material;
}

/** The film of tears along the lower lid: no colour of its own, only the light it catches. */
export function tearMaterial(finish?: Finish): THREE.MeshStandardMaterial {
  const uniforms = { uBakeAmount: { value: 0 }, uPixel: { value: 0.001 } };
  const material = standard('tears', { color: 0x000000, roughness: 0.12, transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false, envMapIntensity: 0.8 }, finish, shader => { // design-ok: water adds only its reflection
    Object.assign(shader.uniforms, uniforms);
    patch(shader, {
      // The film is half a millimetre wide. Where a pixel is wider it lights only its share of it.
      vertexPars: 'uniform float uPixel;\nvarying float vFilm;', vertexEnd: 'vFilm = min( 1.0, 0.0005 * length( modelViewMatrix[ 0 ].xyz ) / max( -mvPosition.z * uPixel, 1e-9 ) );', pars: 'varying float vFilm;',
      replace: { '#include <color_fragment>': 'diffuseColor.a *= vFilm * vFilm;' }, direct: direct('RE_Direct_Tears', `${STANDARD_BODY}
  reflectedLight.directSpecular = min( reflectedLight.directSpecular, directLight.color * mix( 0.2, 10.0, vFilm * vFilm ) );
`), tint: 'vec3( 1.0 )', sky: '1.0' });
  });
  material.userData.uniforms = uniforms;
  return material;
}

// ---------------------------------------------------------------- lashes and brows

export function fibreMaterial(color: THREE.ColorRepresentation, finish?: Finish, /** Less than half the brows' light without it. */ lash: THREE.Color = new THREE.Color(color).multiplyScalar(0.45)): THREE.MeshStandardMaterial {
  const uniforms = { uWet: dry(), uBakeAmount: { value: 0 }, uPixel: { value: 0.001 }, uLash: { value: lash } };
  const material = standard('fibres', { color, roughness: 0.55, transparent: true, depthWrite: false, side: THREE.DoubleSide, forceSinglePass: true, envMapIntensity: 0.35 }, finish, shader => {
    Object.assign(shader.uniforms, uniforms);
    patch(shader, {
      wet: true,
      // A hair narrower than a pixel is widened to one and drawn fainter by the same factor.
      vertexPars: 'uniform float uPixel;\nvarying float vHair;\nvarying vec2 vFibre;',
      vertexEnd: /* glsl */`
        {
          vec3 across = bake.rgb * 2.0 - 1.0;
          float span = length( across ), half_ = bake.a * 0.0002;
          float metre = length( modelViewMatrix[ 0 ].xyz );
          float pixel = -mvPosition.z * uPixel / metre;      // a pixel at this depth, in metres on the figure
          float wide = max( half_, pixel * 0.55 );
          vHair = span > 0.2 ? half_ / wide : 0.0;
          vFibre = uv;
          if ( span > 0.2 ) {
            mvPosition.xyz += normalize( mat3( modelViewMatrix ) * across ) * ( wide - half_ ) * metre;
            gl_Position = projectionMatrix * mvPosition;
          }
        }`,
      pars: 'uniform vec3 uLash;\nvarying float vHair;\nvarying vec2 vFibre;', direct: direct('RE_Direct_Fibre', STANDARD_BODY), tint: 'vec3( 1.0 )', sky: '0.75',
      replace: { '#include <color_fragment>': /* glsl */`
        float brow = step( 10.0, vFibre.x );
        diffuseColor.rgb = mix( uLash, diffuseColor.rgb * ( 0.8 + 0.5 * fract( vFibre.x ) ), brow ) * ( 1.0 - 0.35 * wetHere );
        diffuseColor.a *= saturate( vHair * mix( 1.25, 1.1, brow ) );` }
    });
  });
  material.userData.uniforms = uniforms;
  return material;
}

// ---------------------------------------------------------------- hair

const HASH = /* glsl */`
vec3 hash3( vec2 p ) { vec3 q = fract( vec3( p.xyx ) * vec3( 0.1031, 0.1030, 0.0973 ) ); q += dot( q, q.yxz + 33.33 ); return fract( ( q.xxy + q.yzz ) * q.zyx ); }`;

/** Closely cropped coils, drawn as thin shells over the scalp. */
export function croppedHairMaterial(color: THREE.ColorRepresentation, finish?: Finish): THREE.MeshStandardMaterial {
  const uniforms = { uBakeAmount: { value: 0 } };
  const material = standard('cropped', { color, roughness: 0.78, transparent: true, envMapIntensity: 0.4 }, finish, shader => {
    Object.assign(shader.uniforms, uniforms);
    patch(shader, {
      vertexPars: 'varying vec2 vScalp;', vertexEnd: 'vScalp = uv;', pars: `varying vec2 vScalp;\n${HASH}`, direct: direct('RE_Direct_Coil', STANDARD_BODY), tint: 'vec3( 1.0 )', sky: '1.0',
      replace: { '#include <color_fragment>': /* glsl */`
        float t = vBake.r;
        vec2 at = vScalp / 0.00095;
        // locks of about 3 mm stand a little higher or lower and catch the light apart
        vec2 lockAt = vScalp / 0.0031 + 0.35 * sin( vScalp.yx / 0.0017 );
        float lock = 1.0, lockId = 0.5;
        for ( int j = -1; j <= 1; j++ ) for ( int i = -1; i <= 1; i++ ) { vec2 c = floor( lockAt ) + vec2( i, j ); vec3 h = hash3( c + 71.0 ); float d = length( lockAt - c - h.xy ); if ( d < lock ) { lock = d; lockId = h.z; } }
        float blur = length( fwidth( at ) );
        vec2 cell = floor( at );
        float near_ = 9.0, id = 0.0;
        for ( int j = -1; j <= 1; j++ ) for ( int i = -1; i <= 1; i++ ) {
          vec2 c = cell + vec2( i, j );
          vec3 h = hash3( c );
          // every coil winds as it rises
          vec2 p = c + h.xy + 0.34 * vec2( cos( t * 7.5 + h.z * 6.28 ), sin( t * 7.5 + h.z * 6.28 ) ) * smoothstep( 0.0, 0.3, t );
          float d = length( at - p );
          if ( d < near_ ) { near_ = d; id = h.z; }
        }
        float tall = ( 0.55 + 0.45 * id ) * ( 0.62 + 0.38 * lockId ) * ( 1.0 - 0.45 * smoothstep( 0.25, 0.75, lock ) );
        float body = 1.0 - smoothstep( 0.36, 0.36 + max( 0.16, blur ), near_ + 0.22 * t / tall );
        body *= 1.0 - smoothstep( tall - 0.07, tall, t );
        float mean_ = 0.62 * ( 1.0 - t ) * ( 1.0 - 0.5 * t );
        float cover = mix( body, mean_, smoothstep( 0.5, 1.6, blur ) );
        // the edge of the crop thins out hair by hair, with a barber's line
        cover *= smoothstep( 0.0, 0.25, vBake.g - 0.75 * id );
        if ( cover < 0.04 ) discard;
        diffuseColor.a = cover;
        diffuseColor.rgb *= ( 0.30 + 1.3 * t / max( tall, 0.3 ) ) * ( 0.7 + 0.6 * id ) * ( 0.75 + 0.5 * lockId );
        openSky = 0.35 + 0.65 * t;` }
    });
  });
  material.userData.uniforms = uniforms;
  return material;
}

// ---------------------------------------------------------------- cloth

export interface ClothLook {
  /** Colour of each garment of the mesh, by the whole part of u over 10, and of its stitching. */
  colors: THREE.ColorRepresentation[]; thread: THREE.ColorRepresentation;
  /** Threads per metre, relief, roughness, fuzz (light caught by loose fibre at grazing angles) and, 0 to 1, how much light passes through. */
  threads: number; relief: number; roughness: number; fuzz: number; sheer: number;
  /** A fabric of FABRICS for each dye. Without it, the one set of numbers above goes for the whole person. */
  fabrics?: string[];
  /** Metres of a band sewn round every opening of the first garment, whose hem distance (vBake.a) is then the distance to that opening. */
  bound?: number;
  /** A pattern printed on the first dye, textures/humans/print-<name>.ktx2, a tile of PRINT_M metres; the dye multiplies it. */
  print?: string;
}
/** Metres of cloth one tile of a print covers. */
export const PRINT_M = 0.6;
/** docs/wardrobe-guide.md section 04: threads per metre, relief, roughness, fuzz, sheer, rib (over the whole piece), diagonal grain; folds: how readily it keeps small ones, and how far a bent joint deepens them. */
export const FABRICS: Record<string, Pick<ClothLook, 'threads' | 'relief' | 'roughness' | 'fuzz' | 'sheer'> & { rib: number; diagonal: number; folds: [number, number] }> = {
  worsted: { threads: 5200, relief: 0.10, roughness: 0.76, fuzz: 0.05, sheer: 0, rib: 0, diagonal: 0.15, folds: [0.2, 0.9] },
  jersey: { threads: 3000, relief: 0.07, roughness: 0.78, fuzz: 0.16, sheer: 0, rib: 0.07, diagonal: 0, folds: [0.18, 0.8] },
  rib: { threads: 2600, relief: 0.14, roughness: 0.82, fuzz: 0.2, sheer: 0, rib: 1, diagonal: 0, folds: [0.22, 0.6] },
  crepe: { threads: 1700, relief: 0.42, roughness: 0.72, fuzz: 0.26, sheer: 0, rib: 0, diagonal: 0, folds: [0.28, 1.0] },
  twill: { threads: 3600, relief: 0.14, roughness: 0.74, fuzz: 0.05, sheer: 0, rib: 0, diagonal: 1, folds: [0.36, 1.2] },
  satin: { threads: 7000, relief: 0.0, roughness: 0.32, fuzz: 0, sheer: 0, rib: 0, diagonal: 0, folds: [0.35, 1.0] },
  leather: { threads: 900, relief: 0.32, roughness: 0.45, fuzz: 0, sheer: 0, rib: 0, diagonal: 0, folds: [0.1, 0.5] },
  // Swimwear with a lining: a tight knit under tension, which keeps no folds and creases only where a joint pushes it together. Rubber: straps, whistles, watches.
  lycra: { threads: 6200, relief: 0.05, roughness: 0.64, fuzz: 0.035, sheer: 0, rib: 0, diagonal: 0, folds: [0.015, 0.4] },
  // A swimming suit of matte knit: the stitches show at arm's length, and it takes the light softly.
  swimknit: { threads: 3400, relief: 0.17, roughness: 0.80, fuzz: 0.09, sheer: 0, rib: 0, diagonal: 0, folds: [0.03, 0.55] },
  // A thin printed beach cloth: the sun shines through it, and it falls in many small folds.
  voile: { threads: 4600, relief: 0.10, roughness: 0.62, fuzz: 0.05, sheer: 0.42, rib: 0, diagonal: 0, folds: [0.42, 1.0] },
  // Light cotton of a beach wrap: opaque, a quiet weave, folds that stay.
  cotton: { threads: 2800, relief: 0.13, roughness: 0.78, fuzz: 0.12, sheer: 0.04, rib: 0, diagonal: 0, folds: [0.34, 1.05] },
  // A pressed shirt: a close smooth weave that keeps no folds. A silk tie: a fine diagonal and a soft shine.
  poplin: { threads: 6400, relief: 0.05, roughness: 0.72, fuzz: 0.04, sheer: 0, rib: 0, diagonal: 0, folds: [0.05, 0.6] },
  silk: { threads: 5200, relief: 0.10, roughness: 0.50, fuzz: 0.03, sheer: 0, rib: 0, diagonal: 1, folds: [0.03, 0.4] },
  // Rings and studs, too small to need a material of their own.
  metal: { threads: 900, relief: 0, roughness: 0.24, fuzz: 0, sheer: 0, rib: 0, diagonal: 0, folds: [0, 0] },
  rubber: { threads: 900, relief: 0, roughness: 0.48, fuzz: 0, sheer: 0, rib: 0, diagonal: 0, folds: [0, 0] }
};
/** The garments of one person that can have a dye and a fabric of their own. */
const PARTS = [0, 1, 2, 3, 4];
export function clothMaterial(look: ClothLook, shared: SharedMaps, finish?: Finish): THREE.MeshStandardMaterial {
  const colors = PARTS.map(i => new THREE.Color(look.colors[Math.min(i, look.colors.length - 1)]));
  const pieces = PARTS.map(i => FABRICS[look.fabrics?.[i] ?? ''] ?? { ...look, rib: 0, diagonal: 0, folds: [0.3, 0.8] as [number, number] });
  const uniforms = {
    uWet: dry(), uBakeAmount: { value: 1 }, uWeave: { value: shared.weave }, uFolds: { value: shared.folds }, uCrease: { value: pieces.map(f => new THREE.Vector2(...f.folds)) }, uDye: { value: colors }, uThread: { value: new THREE.Color(look.thread) }, uBound: { value: look.bound ?? 0 },
    uCloth: { value: pieces.map(f => new THREE.Vector4(f.threads / 16, f.relief, f.fuzz, f.sheer)) },
    uFabric: { value: pieces.map(f => new THREE.Vector3(f.roughness, f.rib, f.diagonal)) }
  };
  const print = look.print ? shared.print : undefined;
  if (print) Object.assign(uniforms, { uPrint: { value: print } });
  const material = standard(print ? 'cloth-printed' : 'cloth', { roughness: look.roughness, side: THREE.DoubleSide, envMapIntensity: 0.5 }, finish, shader => {
    Object.assign(shader.uniforms, uniforms);
    patch(shader, {
      wet: true, vertexPars: 'varying vec2 vCloth;\nvarying float vMetre;\nvarying float vBent;',
      // How far the two bones that share a point have turned against each other: cloth is pushed together there, and creases.
      vertexEnd: `vCloth = uv;
        vMetre = length( modelViewMatrix[ 0 ].xyz );
        vBent = 0.0;
        #ifdef USE_SKINNING
        {
          vec3 one = normalize( mat3( boneMatX ) * normal ), two = normalize( mat3( boneMatY ) * normal ), up1 = normalize( mat3( boneMatX )[ 1 ] ), up2 = normalize( mat3( boneMatY )[ 1 ] );
          vBent = min( 1.0, 4.0 * skinWeight.x * skinWeight.y * ( length( one - two ) + length( up1 - up2 ) ) );
        }
        #endif`,
      pars: /* glsl */`
        uniform sampler2D uWeave, uFolds; uniform vec2 uCrease[ 5 ]; uniform vec3 uDye[ 5 ]; uniform vec3 uThread; uniform vec4 uCloth[ 5 ]; uniform vec3 uFabric[ 5 ]; uniform float uBound;
        ${print ? 'uniform sampler2D uPrint;' : ''}
        int clothPart = 0;
        varying vec2 vCloth;
        varying float vBent;
        vec3 fold = vec3( 0.0 );        // slope along the cloth's coordinates, and height
        varying float vMetre;          // a metre on the figure, in units of the scene
        ${HASH}
        float clothHeight = 0.0;
        /** A row of stitches at distance \`at\` from a seam: x cover of the thread, y how far the cloth is drawn in round it. */
        vec2 stitches( float d, float at, float along ) {
          float w = 0.00042, px = fwidth( d ) + 1e-6;
          float line = 1.0 - smoothstep( w - px, w + px, abs( d - at ) );
          float s = fract( along / 0.0028 ), ps = fwidth( along / 0.0028 );
          float dash = mix( smoothstep( 0.08, 0.16, s ) * ( 1.0 - smoothstep( 0.78, 0.88, s ) ), 0.72, smoothstep( 0.25, 0.6, ps ) );
          return vec2( line * dash, exp( -pow( ( d - at ) / 0.0011, 2.0 ) ) * ( 0.6 + 0.4 * dash ) );
        }
        vec3 clothBump( vec3 n, float h, float face ) {
          vec3 dx = dFdx( -vViewPosition ) / vMetre, dy = dFdy( -vViewPosition ) / vMetre;
          vec3 r1 = cross( dy, n ), r2 = cross( n, dx );
          float det = dot( dx, r1 ) * face;
          vec3 g = sign( det ) * ( dFdx( h ) * r1 + dFdy( h ) * r2 );
          vec3 bumped = abs( det ) * n - g;
          return dot( bumped, bumped ) > 1e-20 ? normalize( bumped ) : n;
        }`,
      direct: direct('RE_Direct_Cloth', /* glsl */`${STANDARD_BODY}
        float behind = saturate( -dot( geometryNormal, directLight.direction ) ) * uCloth[ clothPart ].w;
        reflectedLight.directDiffuse += behind * directLight.color * mix( sqrt( openTo( directLight.direction ) ), 1.0, 0.4 ) * BRDF_Lambert( material.diffuseContribution );`),
      tint: 'vec3( 0.92, 1.0, 1.0 )',
      sky: '0.08 + 0.92 * vBake.r',      // light also comes off the skin and hair that shade it
      replace: {
        '#include <color_fragment>': /* glsl */`
          int part = int( floor( vCloth.x / 10.0 + 0.0001 ) );
          clothPart = clamp( part, 0, 4 );
          vec4 fab = uCloth[ clothPart ];
          vec3 kind = uFabric[ clothPart ];
          vec3 dye = part == 0 ? uDye[ 0 ] : part == 1 ? uDye[ 1 ] : part == 2 ? uDye[ 2 ] : part == 3 ? uDye[ 3 ] : uDye[ 4 ];
          vec2 cloth = vec2( vCloth.x - 10.0 * float( part ), vCloth.y );
          // The back of a print is paler: the ink does not go all the way through.
          ${print ? `if ( part == 0 ) { vec3 ink = texture2D( uPrint, cloth / ${PRINT_M.toFixed(2)} ).rgb; dye *= gl_FrontFacing ? ink : mix( ink, vec3( 0.30, 0.36, 0.36 ), 0.45 ); }` : ''}
          vec4 weave = texture2D( uWeave, cloth * fab.x );
          {
            // Two tiles of unlike size, the second leaning the other way, so that nothing repeats over a person. A hem and a seam are doubled and lie flat.
            float much = ( uCrease[ clothPart ].x + uCrease[ clothPart ].y * vBent ) * smoothstep( 0.0, 0.5, vBake.a ) * smoothstep( 0.0, 0.35, vBake.g ) * ( 1.0 - 0.7 * vBake.b );
            vec2 shifted = cloth + 0.37 * float( part );
            vec4 broad = texture2D( uFolds, shifted / 0.36 ), small = texture2D( uFolds, vec2( -shifted.x * 0.94 + shifted.y * 0.34, shifted.x * 0.34 + shifted.y * 0.94 ) / 0.205 );
            vec2 turned = small.xy * 2.0 - 1.0;
            // From some metres off the small ones would only blotch the light.
            turned *= 1.0 - smoothstep( 0.0012, 0.0035, max( fwidth( cloth.x ), fwidth( cloth.y ) ) );
            fold.xy = ( ( broad.xy * 2.0 - 1.0 ) + 0.45 * ( 0.3 + vBent ) * vec2( -turned.x * 0.94 + turned.y * 0.34, turned.x * 0.34 + turned.y * 0.94 ) ) * much;
            fold.z = ( broad.z - 0.3 ) * much;
            openSky *= clamp( 1.0 + 0.32 * fold.z, 0.75, 1.0 );
          }
          float seam = vBake.g * 0.04, hem = vBake.a * 0.04;
          float along = abs( dFdx( seam ) * dFdx( cloth.x ) + dFdy( seam ) * dFdy( cloth.x ) ) > abs( dFdx( seam ) * dFdx( cloth.y ) + dFdy( seam ) * dFdy( cloth.y ) ) ? cloth.y : cloth.x;
          vec2 sew = vec2( 0.0 );
          float cord = part == 1 && fab.w < 0.0 ? 1.0 : 0.0;
          if ( vBake.g < 0.9 ) { sew = stitches( seam, 0.0019, along ); }
          float band = 0.0;
          #ifdef BOUND
          // The badge from afar: strokes narrower than a pixel would flicker, so they go over into its cream ground; the half sun stays.
          if ( part == 3 ) dye = mix( dye, mix( uDye[ 1 ], uDye[ 3 ], 0.18 ), smoothstep( 0.0008, 0.0020, max( fwidth( cloth.x ), fwidth( cloth.y ) ) ) * ( 1.0 - smoothstep( 0.6, 0.9, vBake.a ) ) );
          if ( part == 0 && hem < 0.03 ) {
            // The band is folded over the raw edge: thicker than the cloth, a groove where it ends, a row of stitches on it and one beside it.
            sew = max( sew, max( stitches( hem, uBound - 0.0013, along ), stitches( hem, uBound + 0.0024, along ) ) );
            band = 0.00045 * ( 1.0 - smoothstep( uBound - 0.0006, uBound + 0.0004, hem ) ) - 0.00025 * exp( -pow( ( hem - uBound - 0.0003 ) / 0.0006, 2.0 ) );
          }
          #else
          if ( vBake.a < 0.9 ) { vec2 low = stitches( hem, 0.0215, cloth.x ); sew = max( sew, low ); }
          #endif
          if ( part >= 3 ) sew = vec2( 0.0 );      // a shirt under a jacket ends out of sight
          float edge = 1.0 - smoothstep( 0.0, 0.0011, seam );
          float ribs = max( vBake.b, kind.y ) * ( 0.5 + 0.5 * cos( cloth.x * 6.28318 / 0.0046 ) ) * ( 1.0 - smoothstep( 0.2, 0.6, fwidth( cloth.x / 0.0046 ) ) );
          float worn = 0.5 + 0.5 * sin( cloth.x * 31.0 + 2.0 * sin( cloth.y * 23.0 ) ) * sin( cloth.y * 41.0 + 1.3 );
          diffuseColor.rgb = dye * ( 0.90 + 0.14 * weave.a * ( 1.0 - smoothstep( 0.3, 1.0, fwidth( cloth.x * fab.x * 16.0 ) ) ) ) * ( 0.95 + 0.07 * worn ) * ( 1.0 - 0.22 * edge ) * ( 0.86 + 0.14 * ( 1.0 - ribs * 0.6 ) );
          // Thread is matched to its cloth: the person's own colour on the outer garment, a shade of the dye on the rest.
          diffuseColor.rgb = mix( diffuseColor.rgb, part == 0 ? uThread : dye * 0.72, sew.x * 0.6 );
          diffuseColor.rgb *= 1.0 + 0.05 * clamp( fold.z, -0.6, 0.6 );
          diffuseColor.rgb *= 1.0 - 0.16 * sew.y * ( 1.0 - sew.x );
          float grain = ( cloth.x + cloth.y ) / 0.0016;
          float twill = kind.z * cos( grain * 6.28318 ) * ( 1.0 - smoothstep( 0.2, 0.55, fwidth( grain ) ) );
          diffuseColor.rgb *= 1.0 + 0.035 * twill;
          clothHeight = -0.00030 * sew.y + 0.00022 * sew.x - 0.0005 * edge + 0.00045 * ribs + 0.00002 * twill + band;`,
        '#include <roughnessmap_fragment>': 'float roughnessFactor = mix( uFabric[ clothPart ].x, 0.50, 0.75 * wetHere );',
        '#include <normal_fragment_maps>': /* glsl */`
          float face = gl_FrontFacing ? 1.0 : -1.0;
          // Decimation can leave a triangle wound against its vertex normals; a sheet seen from the front never faces away.
          if ( dot( normal, normalize( vViewPosition ) ) < -0.2 ) normal = -normal;
          normal = clothBump( normal, clothHeight, 1.0 );
          {
            vec3 dx = dFdx( -vViewPosition ), dy = dFdy( -vViewPosition );
            vec2 du = dFdx( cloth ), dv = dFdy( cloth );
            float det = du.x * dv.y - du.y * dv.x;
            vec3 T = ( dx * dv.y - dy * du.y ) * sign( det ), B = ( dy * du.x - dx * dv.x ) * sign( det );
            float lt = length( T ), lb = length( B );
            // where the cloth's coordinates are squeezed (a seam between two panels) the weave would smear: leave it out
            float even = abs( det ) / max( length( cross( dx, dy ) ) / ( vMetre * vMetre ), 1e-14 );
            vec2 s = ( weave.xy * 2.0 - 1.0 ) * uCloth[ clothPart ].y;
            s += fold.xy;
            s *= smoothstep( 0.25, 0.5, even ) * ( 1.0 - smoothstep( 2.0, 4.0, even ) );
            if ( abs( det ) > 1e-12 && lt > 0.0 && lb > 0.0 ) normal = normalize( normal + T / lt * s.x - B / lb * s.y );
          }
          if ( wetHere > 0.0 ) {
            // Water between the threads instead of air: darker, deeper, no fuzz.
            vec2 mm = cloth * 1000.0;
            vec3 drop = wetDrops( mm, 7.0, 0.14 ) + 0.5 * wetDrops( mm + 17.0, 2.6, 0.12 );
            diffuseColor.rgb = mix( diffuseColor.rgb, pow( diffuseColor.rgb, vec3( 1.12 ) ) * 0.62, wetHere );
            vec3 dx = dFdx( -vViewPosition ), dy = dFdy( -vViewPosition );
            normal = normalize( normal + wetFilm * 0.45 * ( normalize( dx ) * dot( drop.xy, normalize( dFdx( mm ) + 1e-6 ) ) + normalize( dy ) * dot( drop.xy, normalize( dFdy( mm ) + 1e-6 ) ) ) );
            roughnessFactor = mix( roughnessFactor, 0.16, wetFilm * min( 1.0, drop.z ) );
          }
          diffuseColor.rgb += ( 1.0 - wetHere ) * dye * uCloth[ clothPart ].z * pow( 1.0 - saturate( dot( normal, normalize( vViewPosition ) ) ), 3.0 );`
      }
    });
  });
  if (look.bound) Object.assign(material, { defines: { STANDARD: '', BOUND: '' } });
  material.userData.uniforms = uniforms;
  return material;
}

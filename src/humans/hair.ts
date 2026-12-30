/**
 * Hair of strand cards (docs/specs/human-characters-spec.md section 8). A card carries one of eight clumps of the strand sheet; the shader lights it as fibres, with the two
 * highlights of real hair: one at the surface, tinted like the light and shifted to the root, and one that has passed through the strand, tinted by it and shifted to the tip.
 * The mesh is drawn in one pass, its soft edges spread over the samples of a pixel, so it needs no sorting and writes depth.
 */
import * as THREE from 'three';
import { attachHumanPatch, dry, type Finish, type SharedMaps } from './materials';

export interface HairLook { root: THREE.ColorRepresentation; tip: THREE.ColorRepresentation; gloss: THREE.ColorRepresentation; wet?: number; /** 1 cut short: strands end one by one over half of a card, and a card is of one shade, so that none can be told from its neighbours. */ short?: number }

export function hairCardMaterial(look: HairLook, shared: SharedMaps, finish?: Finish): THREE.MeshStandardMaterial {
  const uniforms = {
    uWet: dry(), uBakeAmount: { value: 1 }, uSway: { value: new THREE.Vector3() }, uShort: { value: look.short ?? 0 }, uStrands: { value: shared.strands }, uRoot: { value: new THREE.Color(look.root) }, uTip: { value: new THREE.Color(look.tip) }, uGloss: { value: new THREE.Color(look.gloss) }
  };
  return attachHumanPatch('hair', { roughness: 0.42, side: THREE.DoubleSide, envMapIntensity: 0.45, alphaToCoverage: true }, finish, uniforms, {
    wet: true,
    vertexPars: 'uniform vec3 uSway;\nattribute vec2 uv2;\nvarying vec2 vCard;\nvarying vec3 vStrand;',
    // The ends trail behind what the head does; away from the neck and never into it.
    vertexMove: '{ float loose = bake.b * bake.b; transformed += loose * vec3( uSway.x, uSway.y, uSway.z * clamp( position.z / 0.05, -1.0, 1.0 ) ); }',
    vertexEnd: 'vCard = uv;\n{ vec4 s4 = vec4( octDecode( uv2 ), 0.0 );\n#ifdef USE_SKINNING\ns4 = skinMatrix * s4;\n#endif\nvStrand = normalMatrix * s4.xyz; }',
    pars: /* glsl */`
      uniform sampler2D uStrands; uniform float uShort; uniform vec3 uRoot, uTip, uGloss;
      varying vec2 vCard;
      varying vec3 vStrand;
      vec3 strandT = vec3( 0.0, 1.0, 0.0 );
      vec4 strand = vec4( 1.0 );
      float strandLobe( vec3 T, vec3 H, float shift, vec3 N, float power ) {
        float th = dot( normalize( T + N * shift ), H );
        return smoothstep( -1.0, 0.0, th ) * pow( max( 0.0, 1.0 - th * th ), power * 0.5 );
      }`,
    tint: 'vec3( 0.9, 1.0, 1.05 )',
    direct: ['RE_Direct_Hair', /* glsl */`
      vec3 L = directLight.direction, H = normalize( L + geometryViewDir );
      // light finds its way between strands: the baked cone counts for half
      float sun = mix( mix( 0.45, 0.8, uShort ), 1.0, openTo( L ) );
      // A fibre has no facing side: what it returns falls with the angle to its length, and the mass of hair behind it keeps the far side dark.
      float across = sqrt( max( 0.0, 1.0 - pow( dot( strandT, L ), 2.0 ) ) );
      float mass = saturate( dot( mix( openWay(), geometryNormal, 0.5 * uShort ), L ) * 0.6 + 0.42 );
      vec3 lit = directLight.color * sun;
      reflectedLight.directDiffuse += lit * across * mass * BRDF_Lambert( material.diffuseContribution ) * 1.1;
      float jitter = ( strand.b - 0.5 ) * 0.16;
      vec3 first = vec3( 0.035 ) * strandLobe( strandT, H, -0.10 + jitter, geometryNormal, 170.0 );
      vec3 second = uGloss * 0.17 * strandLobe( strandT, H, 0.13 + jitter, geometryNormal, 26.0 );
      reflectedLight.directSpecular += lit * ( first * ( 1.0 + 0.5 * wetFilm ) + second * ( 1.0 - 0.75 * wetHere ) ) * mass * strand.r;
      // Against the light the thin outer hair glows.
      float rim = pow( saturate( dot( -L, geometryViewDir ) ), 5.0 ) * vBake.g;
      reflectedLight.directDiffuse += lit * rim * uGloss * 0.35 * strand.r;`],
    replace: {
      // The sky's mirror image in a head of hair is broken up by the strands and takes their colour.
      'vec3 totalDiffuse =': /* glsl */`reflectedLight.indirectSpecular *= uGloss * 0.9;
      #if defined( USE_ENVMAP ) && defined( ENVMAP_TYPE_PMREM )
      {
        // A strand mirrors a whole cone of the sky about its length: under light from straight above, which finds nothing on hanging hair, this is its sheen.
        vec3 facing = cross( cross( strandT, geometryViewDir ), strandT );
        vec3 out_ = normalize( facing / max( length( facing ), 1e-3 ) + 0.7 * normal );
        reflectedLight.indirectSpecular += getIBLRadiance( geometryViewDir, out_, 0.46 ) * ( vec3( 0.05 ) + uGloss * 0.32 ) * ( 0.35 + 0.95 * strand.r ) * mix( 0.6, 1.0, strand.g ) * openSky * openSky * mix( 1.0, 0.5, uShort ) * ( 1.0 - 0.45 * wetHere );
      }
      #endif
      vec3 totalDiffuse =`,
      '#include <color_fragment>': /* glsl */`
        strand = texture2D( uStrands, vCard );
        // alpha is sharpened to about a pixel's width; what is left of the edge goes to the samples (alphaToCoverage), a little of it dithered between their steps
        float soft = saturate( ( strand.a - 0.42 ) / max( fwidth( strand.a ), 0.10 ) + 0.5 );
        float grain = fract( 52.9829189 * fract( dot( gl_FragCoord.xy, vec2( 0.06711056, 0.00583715 ) ) ) );
        float down = vBake.b;
        // strands leave the scalp and end one by one, not along the edge of the card
        soft *= smoothstep( 0.0, 0.006 + 0.03 * uShort, down - mix( 0.010, 0.09, uShort ) * strand.b ) * ( 1.0 - smoothstep( 0.0, 0.070 + 0.05 * uShort, down - 1.0 + mix( 0.48 * strand.b * strand.b, 0.62 * strand.b, uShort ) ) );
        // A clump narrows to a lock: its outer strands stop first, and at the scalp they start later. As a whole card it showed as a block, most of all along the hairline.
        // The coat under the cards (no thin outer hair: bake.g is 0) stays whole.
        float edge = 1.0 - abs( 2.0 * fract( vCard.x * 8.0 ) - 1.0 ), ragged = edge + 0.5 * ( strand.b - 0.5 );
        if ( vBake.g > 0.2 ) soft *= smoothstep( 0.0, 0.10, ragged - mix( 0.40, 0.95, uShort ) * down * sqrt( down ) ) * smoothstep( 0.0, 0.12, ragged - 0.5 * ( 1.0 - smoothstep( 0.0, 0.16, down ) ) );
        // Wet, the strands draw together into clumps and show what is between them.
        if ( wetHere > 0.0 ) soft *= mix( 1.0, smoothstep( 0.10, 0.42, strand.g + 0.25 * vBake.b * 0.5 ), 0.55 * wetHere * smoothstep( 0.1, 0.5, down ) );
        soft += ( grain - 0.5 ) * 0.22 * step( 0.02, soft ) * step( soft, 0.98 );
        if ( soft < 0.1 ) discard;
        diffuseColor.a = saturate( soft );
        diffuseColor.rgb = mix( uRoot, uTip, mix( smoothstep( 0.05, 1.0, down ), 0.5 + 0.3 * ( strand.b - 0.5 ), 0.8 * uShort ) ) * mix( 0.55 + 0.75 * strand.r, 0.74 + 0.40 * strand.r, 0.8 * uShort ) * ( 0.82 + 0.36 * strand.b );
        // deeper strands of a clump lie in the shade of the others
        diffuseColor.rgb *= mix( 0.6, 1.0, strand.g ) * mix( mix( 0.7, 0.92, uShort ), 1.0, vBake.r );
        diffuseColor.rgb = mix( diffuseColor.rgb, pow( diffuseColor.rgb, vec3( 1.15 ) ) * 0.42, wetHere );
        openSky = mix( 0.45 + 0.55 * vBake.r, 0.82 + 0.18 * vBake.r, uShort );`,
      '#include <normal_fragment_maps>': /* glsl */`
        strandT = normalize( vStrand );
        // Cards are lit by the form of the hair, not by their own facing; within a card the strands' heights turn the light a little.
        normal = normalize( vOpen + ( strand.g - 0.5 ) * 0.35 * cross( strandT, normalize( vViewPosition ) ) );`
    }
  });
}

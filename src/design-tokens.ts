// Concord Deco design tokens (docs/design-language.md sections 2 to 4, card DL0): the built colours, the rotor colours, the twin line widths, the profile and
// motif numbers and the sign face. The values live in assets/design-tokens.json so the Blender kits, the site build and scripts read the same file; this module
// types and exports them for the sim. Pure data: no three.js, no DOM, importable under Node. Living colour (lawn, canopy, blossom, water, sky) stays in
// src/style-palette.ts and the sky state. `npm run design:check` holds the JSON to the doc's tables and counts colour literals that bypass this module.
import raw from '../assets/design-tokens.json';

export type ColourToken =
  | 'ivory' | 'regolithGrey' | 'basalt' | 'aluminium' | 'glass'
  | 'bronzeShade' | 'bronze' | 'bronzePolish'
  | 'verdigris' | 'verdigrisLight'
  | 'vermilion' | 'amber' | 'cyan';

/** R9 service finishes for carbon jackets and metallic restraints. */
export const TENDON_FINISHES = raw.tendonFinishes;

/** Built colours, sRGB hex strings (R7). Bronze is a line, never a field larger than a door; no pure black or white exists in the language. */
export const COLOUR: Readonly<Record<ColourToken, string>> = raw.colours;
/** The same colour as a number, for `new THREE.Color(colourHex('ivory'))` and vertex colour tables. */
export const colourHex = (name: ColourToken): number => parseInt(COLOUR[name].slice(1), 16);

/** A built colour made from the tokens (sRGB arithmetic): `token` taken toward `toward` by `share`, then scaled. Finishes and display grounds are tints of the palette. */
export function tint(token: ColourToken, scale = 1, toward?: ColourToken, share = 0): string {
  const rgb = (hex: string): number[] => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));
  const a = rgb(COLOUR[token]), b = toward ? rgb(COLOUR[toward]) : a;
  return `#${a.map((v, i) => Math.round(Math.min(255, (v + (b[i]! - v) * share) * scale)).toString(16).padStart(2, '0')).join('')}`;
}

/** House colour of each habitation rotor by zero-based index (0 = rotor 1, aft), as src/rotor-names.ts orders them: doors of its vehicles, the bar on its signs, hull lettering, interface headers. */
export const ROTOR_COLOURS: readonly string[] = raw.rotorColours;
export const INDUSTRIAL_ROTOR_COLOUR: string = raw.industrialRotorColour;
export function rotorColour(index: number): string {
  if (!Number.isInteger(index) || index < 0 || index >= ROTOR_COLOURS.length) throw new RangeError(`habitation rotor ${index} out of range 0..${ROTOR_COLOURS.length - 1}`);
  return ROTOR_COLOURS[index];
}

/** R7: the share of a frame each class may take (ivory or grey mass, basalt and glass, bronze, signal colour). */
export const PROPORTIONS: Readonly<{ mass: number; dark: number; bronze: number; signal: number }> = raw.proportions;

/** R2: the width of one line of the twin line at each scale. Pixels in the interface, metres elsewhere. */
export const TWIN_LINE: Readonly<{ interfacePx: number; signM: number; vehicleM: number; facadeM: number; megaframeM: number; hullM: number }> = raw.twinLine;
/** R2: two equal lines with a gap of one line width. Offsets are measured from the band's lower edge; `total` is the band's height. */
export function twinLine(width: number): { line: number; gap: number; total: number; offsets: readonly [number, number] } {
  return { line: width, gap: width, total: width * 3, offsets: [0, width * 2] };
}

/** R6: the facade datum above the pavement, metres. */
export const STREET_DATUM_HEIGHT_M: number = raw.street.datumHeightM;
/** R3: base as a share of height, the number of crown setbacks and the ratio of each step to the last. */
export const PROFILE: Readonly<{ baseMin: number; baseMax: number; crownSteps: number; crownRatio: number }> = raw.profile;
/** R4: the rising line turns up 1 in 12 over the last sixth of the span at each end. */
export const RISING_LINE: Readonly<{ rise: number; endFraction: number }> = raw.risingLine;
/** R10: minimum radii where there is no weight, the number of positions a sign repeats at, and the least corner radius of an opening onto vacuum as a share of its short side. */
export const ZERO_G: Readonly<{ roomEdgeRadiusM: number; edgeRadiusM: number; signPositions: number; pressureCornerRatio: number }> = raw.zeroG;

/** Section 3: the spoke fan (13 rays bounding 12 bays, five arcs), chevron pitch over height, flutes per group, steps of the notch. */
export const SPOKE_FAN: Readonly<{ rays: number; bays: number; arcs: number }> = raw.motifs.spokeFan;
export const CHEVRON_PITCH: number = raw.motifs.chevronPitch;
export const FLUTE_GROUP: number = raw.motifs.fluteGroup;
export const NOTCH_STEPS: number = raw.motifs.notchSteps;

const quoted = (family: string): string => (/^[a-z-]+$/.test(family) ? family : `"${family}"`);
/**
 * Section 4: the family stack of the sign face, for every canvas painter that letters a sign, a hull name or a vehicle number. The face is Jost 600 in caps;
 * until card DL1 ships the font file the stack falls through to Manrope, which is already loaded. Use `signFont(px)` for a whole canvas `font` value.
 */
export const SIGN_FONT: string = [raw.type.signFamily, ...raw.type.signFallback].map(quoted).join(', ');
export const SIGN_WEIGHT: number = raw.type.signWeight;
/** Letter spacing of the sign face as a share of the font size (+12%). */
export const SIGN_TRACKING: number = raw.type.signTracking;
/** A canvas `font` value in the sign face: `context.font = signFont(48)`. */
export const signFont = (px: number): string => `${SIGN_WEIGHT} ${px}px ${SIGN_FONT}`;
/** Interface faces (already loaded by index.html): headings in caps at +20% tracking, body, and tabular numbers. */
export const INTERFACE_TYPE: Readonly<{ headingFamily: string; headingTracking: number; bodyFamily: string; monoFamily: string }> = raw.type;

/**
 * The interface (section 5 "Interface"; docs/specs/redesign/11-interface-and-graphics.md): panel opacity, the hairline of the twin line under a
 * panel's top edge, the step of the stepped notch, the spacing unit, the least touch target and the type scale. The CSS variables in
 * src/design-tokens.css are generated from these by scripts/design-tokens-css.mjs.
 */
export const INTERFACE: Readonly<{ panelAlpha: number; hairlinePx: number; notchStepPx: number; spacePx: number; touchTargetPx: number; typeScalePx: readonly number[] }> = raw.interface;

/**
 * Signs (section 4 and 6): lettering height for a reading distance, the least glyph height in texels at the near and mid ranges, the rotor bar's
 * width as a share of the plate height, and the pictogram grid and stroke. `capHeightFor(5)` is the cap height that reads at 5 m.
 */
export const SIGN_RULES: Readonly<{ capHeightPerMetre: number; minCapHeightM: number; minGlyphPx: { near: number; mid: number }; barShare: number; pictogramGrid: number; pictogramStroke: number }> = raw.signs;
export const capHeightFor = (readingDistanceM: number): number => Math.max(SIGN_RULES.minCapHeightM, readingDistanceM * SIGN_RULES.capHeightPerMetre);
/** The reading distance a cap height serves (the inverse of capHeightFor). */
export const readingDistanceFor = (capHeightM: number): number => capHeightM / SIGN_RULES.capHeightPerMetre;
/** Cap height of the sign face as a share of its font size (Jost 600, measured from the shipped subset). */
export const SIGN_CAP_RATIO = 0.7;
/** The self-hosted interface faces as canvas family stacks (src/type-faces.ts). Only shop signs, free in lettering (section 4), letter in them on a canvas. */
export const FACES: Readonly<{ heading: string; body: string; mono: string }> = {
  heading: [raw.type.headingFamily, 'sans-serif'].map(quoted).join(', '),
  body: [raw.type.bodyFamily, 'sans-serif'].map(quoted).join(', '),
  mono: [raw.type.monoFamily, 'monospace'].map(quoted).join(', ')
};
/** A token as a canvas `rgba()` value with an alpha (canvas cannot read CSS variables). */
export const colourRgba = (name: ColourToken, alpha: number): string => {
  const n = colourHex(name);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
};

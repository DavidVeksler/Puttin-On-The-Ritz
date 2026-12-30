// Unpacking a kit's geometry after it loads (docs/specs/spaceport-approach-hang-spec.md section 7). Every authored kit widens its quantised attributes to
// floats and merges its parts; done through `getComponent` and in one task that was the longest frame of a flight in, so both live here once.
import type { BufferAttribute, InterleavedBufferAttribute } from 'three';
import { RENDER_MODE, wallNow } from './render-clock';

/** three.js `denormalize`: divisor and lower clamp of a normalised integer array. */
function normaliser(array: ArrayLike<number>): number {
  if (array instanceof Int16Array) return 32767;
  if (array instanceof Uint16Array) return 65535;
  if (array instanceof Int8Array) return 127;
  if (array instanceof Uint8Array || array instanceof Uint8ClampedArray) return 255;
  if (array instanceof Int32Array) return 2147483647;
  if (array instanceof Uint32Array) return 4294967295;
  return 1;
}

/** An attribute's values as tightly packed floats: what `getComponent` returns for every vertex, read straight from the array. */
export function wideFloats(attribute: BufferAttribute | InterleavedBufferAttribute, count = attribute.count): Float32Array {
  const size = attribute.itemSize, out = new Float32Array(count * size);
  const interleaved = 'isInterleavedBufferAttribute' in attribute && attribute.isInterleavedBufferAttribute ? attribute as InterleavedBufferAttribute : null;
  const source = (interleaved ? interleaved.data.array : (attribute as BufferAttribute).array) as ArrayLike<number>;
  const stride = interleaved ? interleaved.data.stride : size, offset = interleaved ? interleaved.offset : 0;
  const scale = attribute.normalized ? normaliser(source) : 1;
  if (scale === 1) {
    for (let i = 0, o = 0, s = offset; i < count; i++, s += stride) for (let k = 0; k < size; k++) out[o++] = source[s + k]!;
  } else {
    for (let i = 0, o = 0, s = offset; i < count; i++, s += stride) for (let k = 0; k < size; k++) out[o++] = Math.max(source[s + k]! / scale, -1);
  }
  return out;
}

/** The next task, so the frame waiting behind a kit's build can draw. Offline renders wait for every kit anyway and never pause. */
export const nextTask = (): Promise<void> => RENDER_MODE ? Promise.resolve() : new Promise(resolve => { setTimeout(resolve, 0); });

/** `await rest()` between the steps of a long build: gives the frame back once the steps since the last pause have run for `budgetMs`. */
export function restEvery(budgetMs: number): () => Promise<void> {
  let since = wallNow();
  return async () => {
    if (RENDER_MODE || wallNow() - since < budgetMs) return;
    await nextTask();
    since = wallNow();
  };
}

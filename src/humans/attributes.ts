import * as THREE from 'three';

type Attribute = THREE.BufferAttribute | THREE.InterleavedBufferAttribute;
/** What a normalized integer is divided by, and the least it may be (three's `denormalize`). */
const RANGE = new Map<Function, [number, number]>([[Int8Array, [127, -1]], [Uint8Array, [255, 0]], [Int16Array, [32767, -1]], [Uint16Array, [65535, 0]]]);

/** The first `size` components of every item, denormalized. Reads the raw array: `getComponent` costs a call and two tests a number. */
export function valuesOf(attribute: Attribute, size: number, out: Float32Array | Float64Array = new Float64Array(attribute.count * size)): Float32Array | Float64Array {
  const mixed = attribute as THREE.InterleavedBufferAttribute, own = !mixed.isInterleavedBufferAttribute;
  const array = attribute.array, stride = own ? attribute.itemSize : mixed.data.stride, offset = own ? 0 : mixed.offset;
  const [by, least] = attribute.normalized ? RANGE.get(array.constructor) ?? [1, -Infinity] : [1, -Infinity];
  for (let i = 0, o = 0, from = offset; i < attribute.count; i++, from += stride) for (let k = 0; k < size; k++) {
    const value = array[from + k] / by;
    out[o++] = value < least ? least : value;
  }
  return out;
}

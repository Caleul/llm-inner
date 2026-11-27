import { sampleStride } from './qpack-codebook';

export function collectSamples(values: Float32Array, rows: number, cols: number): Float32Array {
  const totalGroups = (rows * cols) / 64;
  const stride = sampleStride(totalGroups);
  const out = new Float32Array(Math.min(65_536, Math.ceil(totalGroups / stride) * 64));
  let cursor = 0;
  for (let g = 0; g < totalGroups && cursor + 64 <= out.length; g += stride) {
    const base = g * 64;
    let maxAbs = 0;
    for (let k = 0; k < 64; k += 1) {
      maxAbs = Math.max(maxAbs, Math.abs(values[base + k] ?? 0));
    }
    const inv = maxAbs === 0 ? 0 : 1 / maxAbs;
    for (let k = 0; k < 64; k += 1) {
      out[cursor] = (values[base + k] ?? 0) * inv;
      cursor += 1;
    }
  }
  return out.subarray(0, cursor);
}

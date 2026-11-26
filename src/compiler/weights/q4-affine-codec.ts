import { floatToHalf } from './half-float';

export const Q4_AFFINE_GROUP = 64;
export const Q4_AFFINE_MAGIC = 0x31413451;

export interface Q4AffineMatrix {
  readonly rows: number;
  readonly cols: number;
  readonly groupSize: number;
  readonly scales: Uint16Array;
  readonly biases: Uint16Array;
  readonly codes: Uint8Array;
}

export function encodeQ4AffineMatrix(
  rows: number,
  cols: number,
  values: Float32Array,
): Q4AffineMatrix {
  if (cols % Q4_AFFINE_GROUP !== 0) {
    throw new Error(`Q4 affine cols must be a multiple of ${Q4_AFFINE_GROUP}`);
  }
  const nGrp = cols / Q4_AFFINE_GROUP;
  const scales = new Uint16Array(rows * nGrp);
  const biases = new Uint16Array(rows * nGrp);
  const codes = new Uint8Array((rows * cols) / 2);
  for (let row = 0; row < rows; row += 1) {
    for (let group = 0; group < nGrp; group += 1) {
      const base = row * cols + group * Q4_AFFINE_GROUP;
      let min = Number.POSITIVE_INFINITY;
      let max = Number.NEGATIVE_INFINITY;
      for (let k = 0; k < Q4_AFFINE_GROUP; k += 1) {
        const value = values[base + k] ?? 0;
        if (value < min) {
          min = value;
        }
        if (value > max) {
          max = value;
        }
      }
      const scale = (max - min) / 15;
      const bias = min;
      const groupIndex = row * nGrp + group;
      scales[groupIndex] = floatToHalf(scale);
      biases[groupIndex] = floatToHalf(bias);
      for (let k = 0; k < Q4_AFFINE_GROUP; k += 1) {
        const normalized = scale === 0 ? 0 : ((values[base + k] ?? 0) - bias) / scale;
        const code = Math.max(0, Math.min(15, Math.round(normalized)));
        const byte = row * (cols / 2) + group * (Q4_AFFINE_GROUP / 2) + Math.floor(k / 2);
        codes[byte] = (codes[byte] ?? 0) | (code << (4 * (k % 2)));
      }
    }
  }
  return { rows, cols, groupSize: Q4_AFFINE_GROUP, scales, biases, codes };
}

import { floatToHalf, halfToFloat } from './half-float';

export const SB512_MAGIC = 0x53423531;
export const SB512_BYTES = 272;

export interface Sb512Matrix {
  readonly rows: number;
  readonly cols: number;
  readonly nSB: number;
  readonly codebook: Float32Array;
  readonly scales: Uint16Array;
  readonly codes: Uint8Array;
}

export function encodeSb512Matrix(
  rows: number,
  cols: number,
  values: Float32Array,
  codebook: Float32Array,
): Sb512Matrix {
  if (codebook.length !== 16 || cols % 512 !== 0) {
    throw new Error(`Invalid SB512 shape: rows=${rows} cols=${cols}`);
  }
  const nGrp = cols / 64;
  const nSB = cols / 512;
  const scales = new Uint16Array(rows * nGrp);
  const codes = new Uint8Array(rows * nSB * 256);
  for (let row = 0; row < rows; row += 1) {
    for (let group = 0; group < nGrp; group += 1) {
      const base = row * cols + group * 64;
      let maxAbs = 0;
      for (let k = 0; k < 64; k += 1) {
        const abs = Math.abs(values[base + k] ?? 0);
        if (abs > maxAbs) {
          maxAbs = abs;
        }
      }
      const scaleBits = floatToHalf(maxAbs);
      scales[row * nGrp + group] = scaleBits;
      const scale = halfToFloat(scaleBits);
      for (let k = 0; k < 64; k += 1) {
        const j = group * 64 + k;
        const sb = Math.floor(j / 512);
        const within = j % 512;
        const lane = Math.floor(within / 16);
        const position = within % 16;
        const byte = sb * 256 + lane * 8 + Math.floor(position / 2);
        const normalized = scale === 0 ? 0 : (values[base + k] ?? 0) / scale;
        let best = 0;
        let bestDistance = Number.POSITIVE_INFINITY;
        for (let code = 0; code < 16; code += 1) {
          const distance = Math.abs(normalized - (codebook[code] ?? 0));
          if (distance < bestDistance) {
            bestDistance = distance;
            best = code;
          }
        }
        codes[row * nSB * 256 + byte] =
          (codes[row * nSB * 256 + byte] ?? 0) | (best << (4 * (position % 2)));
      }
    }
  }
  return { rows, cols, nSB, codebook, scales, codes };
}

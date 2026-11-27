import { floatToHalf, halfToFloat } from '../half-float';
import { quantizeToCodebook } from './qpack-codebook';
import { QPACK_GROUP, QPACK_SB } from './qpack-format';

function pack8(codes: readonly number[], bits: number, out: Buffer, offset: number): void {
  let acc = 0;
  for (let i = 0; i < 8; i += 1) {
    acc += (codes[i] ?? 0) * 2 ** (i * bits);
  }
  for (let b = 0; b < bits; b += 1) {
    out[offset + b] = Math.floor(acc / 2 ** (8 * b)) % 256;
  }
}

function unpack8(buffer: Buffer, offset: number, bits: number): number[] {
  let acc = 0;
  for (let b = 0; b < bits; b += 1) {
    acc += (buffer[offset + b] ?? 0) * 2 ** (8 * b);
  }
  return Array.from({ length: 8 }, (_, i) => Math.floor(acc / 2 ** (i * bits)) % 2 ** bits);
}

export function encodeQpackRow(
  values: Float32Array,
  rowBase: number,
  cols: number,
  bits: number,
  centers: Float32Array,
  out: Buffer,
  outOff: number,
): void {
  const nSB = cols / QPACK_SB;
  const codeBytes = (QPACK_SB * bits) / 8;
  let cursor = outOff;
  for (let sb = 0; sb < nSB; sb += 1) {
    const scaleBase = rowBase + sb * QPACK_SB;
    for (let g = 0; g < 8; g += 1) {
      let maxAbs = 0;
      for (let k = 0; k < QPACK_GROUP; k += 1) {
        maxAbs = Math.max(maxAbs, Math.abs(values[scaleBase + g * QPACK_GROUP + k] ?? 0));
      }
      const scaleBits = floatToHalf(maxAbs);
      const scale = halfToFloat(scaleBits);
      out.writeUInt16LE(scaleBits, cursor + g * 2);
      const inv = scale === 0 ? 0 : 1 / scale;
      for (let chunk = 0; chunk < 8; chunk += 1) {
        const codes: number[] = [];
        for (let i = 0; i < 8; i += 1) {
          const value = (values[scaleBase + g * QPACK_GROUP + chunk * 8 + i] ?? 0) * inv;
          codes.push(quantizeToCodebook(value, centers));
        }
        pack8(codes, bits, out, cursor + 16 + (g * 8 + chunk) * bits);
      }
    }
    cursor += 16 + codeBytes;
  }
}

export function decodeQpackRow(
  buffer: Buffer,
  header: {
    dataOff: number;
    rowBytes: number;
    cols: number;
    bits: number;
    cbOff: number;
    levels: number;
  },
  row: number,
): Float32Array {
  const centers = new Float32Array(header.levels);
  for (let c = 0; c < header.levels; c += 1) {
    centers[c] = halfToFloat(buffer.readUInt16LE(header.cbOff + c * 2));
  }
  const values = new Float32Array(header.cols);
  const nSB = header.cols / QPACK_SB;
  const codeBytes = (QPACK_SB * header.bits) / 8;
  let cursor = header.dataOff + row * header.rowBytes;
  for (let sb = 0; sb < nSB; sb += 1) {
    for (let g = 0; g < 8; g += 1) {
      const scale = halfToFloat(buffer.readUInt16LE(cursor + g * 2));
      for (let chunk = 0; chunk < 8; chunk += 1) {
        const codes = unpack8(buffer, cursor + 16 + (g * 8 + chunk) * header.bits, header.bits);
        for (let i = 0; i < 8; i += 1) {
          const idx = sb * QPACK_SB + g * QPACK_GROUP + chunk * 8 + i;
          values[idx] = (centers[codes[i] ?? 0] ?? 0) * scale;
        }
      }
    }
    cursor += 16 + codeBytes;
  }
  return values;
}

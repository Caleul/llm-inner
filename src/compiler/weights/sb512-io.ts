import { floatToHalf, halfToFloat } from './half-float';
import { SB512_BYTES, SB512_MAGIC, Sb512Matrix } from './sb512-codec';

export function writeSb512Matrix(matrix: Sb512Matrix): Buffer {
  const nGrp = matrix.cols / 64;
  const out = Buffer.alloc(48 + matrix.rows * matrix.nSB * SB512_BYTES);
  out.writeUInt32LE(matrix.rows, 0);
  out.writeUInt32LE(matrix.cols, 4);
  out.writeUInt32LE(matrix.nSB, 8);
  out.writeUInt32LE(SB512_MAGIC, 12);
  for (let i = 0; i < 16; i += 1) {
    out.writeUInt16LE(floatToHalf(matrix.codebook[i] ?? 0), 16 + i * 2);
  }
  let offset = 48;
  for (let row = 0; row < matrix.rows; row += 1) {
    for (let sb = 0; sb < matrix.nSB; sb += 1) {
      for (let g = 0; g < 8; g += 1) {
        out.writeUInt16LE(matrix.scales[row * nGrp + sb * 8 + g] ?? 0, offset + g * 2);
      }
      out.set(
        matrix.codes.subarray(
          row * matrix.nSB * 256 + sb * 256,
          row * matrix.nSB * 256 + (sb + 1) * 256,
        ),
        offset + 16,
      );
      offset += SB512_BYTES;
    }
  }
  return out;
}

export function readSb512Codebook(buffer: Buffer, offset: number): Float32Array {
  const codebook = new Float32Array(16);
  for (let i = 0; i < 16; i += 1) {
    codebook[i] = halfToFloat(buffer.readUInt16LE(offset + 16 + i * 2));
  }
  return codebook;
}

export function sb512MatrixSize(rows: number, cols: number): number {
  return 48 + rows * (cols / 512) * SB512_BYTES;
}

export function decodeSb512Matrix(buffer: Buffer, offset: number): Float32Array {
  const rows = buffer.readUInt32LE(offset);
  const cols = buffer.readUInt32LE(offset + 4);
  const nSB = buffer.readUInt32LE(offset + 8);
  if (buffer.readUInt32LE(offset + 12) !== SB512_MAGIC) {
    throw new Error('Invalid SB512 matrix magic');
  }
  const codebook = readSb512Codebook(buffer, offset);
  const values = new Float32Array(rows * cols);
  let cursor = offset + 48;
  for (let row = 0; row < rows; row += 1) {
    for (let sb = 0; sb < nSB; sb += 1) {
      const scales = new Float32Array(8);
      for (let g = 0; g < 8; g += 1) {
        scales[g] = halfToFloat(buffer.readUInt16LE(cursor + g * 2));
      }
      const codes = buffer.subarray(cursor + 16, cursor + SB512_BYTES);
      for (let j = 0; j < 512; j += 1) {
        const lane = Math.floor((j % 512) / 16);
        const position = j % 16;
        const byte = lane * 8 + Math.floor(position / 2);
        const code = ((codes[byte] ?? 0) >>> (4 * (position % 2))) & 15;
        values[row * cols + sb * 512 + j] =
          (codebook[code] ?? 0) * (scales[Math.floor(j / 64)] ?? 0);
      }
      cursor += SB512_BYTES;
    }
  }
  return values;
}

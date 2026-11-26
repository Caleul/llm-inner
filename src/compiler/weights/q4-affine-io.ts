import { halfToFloat } from './half-float';
import { Q4_AFFINE_GROUP, Q4_AFFINE_MAGIC, Q4AffineMatrix } from './q4-affine-codec';

export function q4AffineMatrixSize(rows: number, cols: number): number {
  return 16 + rows * (cols / Q4_AFFINE_GROUP) * 4 + (rows * cols) / 2;
}

export function writeQ4AffineMatrix(matrix: Q4AffineMatrix): Buffer {
  const nGrp = matrix.cols / Q4_AFFINE_GROUP;
  const out = Buffer.alloc(q4AffineMatrixSize(matrix.rows, matrix.cols));
  out.writeUInt32LE(matrix.rows, 0);
  out.writeUInt32LE(matrix.cols, 4);
  out.writeUInt32LE(matrix.groupSize, 8);
  out.writeUInt32LE(Q4_AFFINE_MAGIC, 12);
  let offset = 16;
  for (let i = 0; i < matrix.scales.length; i += 1) {
    out.writeUInt16LE(matrix.scales[i] ?? 0, offset);
    offset += 2;
  }
  for (let i = 0; i < matrix.biases.length; i += 1) {
    out.writeUInt16LE(matrix.biases[i] ?? 0, offset);
    offset += 2;
  }
  out.set(matrix.codes, offset);
  if (matrix.scales.length !== matrix.rows * nGrp) {
    throw new Error('Q4 affine scale count mismatch');
  }
  return out;
}

export function decodeQ4AffineMatrix(buffer: Buffer, offset: number): Float32Array {
  const rows = buffer.readUInt32LE(offset);
  const cols = buffer.readUInt32LE(offset + 4);
  const groupSize = buffer.readUInt32LE(offset + 8);
  if (groupSize !== Q4_AFFINE_GROUP || buffer.readUInt32LE(offset + 12) !== Q4_AFFINE_MAGIC) {
    throw new Error('Invalid Q4 affine matrix header');
  }
  const nGrp = cols / groupSize;
  let cursor = offset + 16;
  const scales = new Float32Array(rows * nGrp);
  for (let i = 0; i < scales.length; i += 1) {
    scales[i] = halfToFloat(buffer.readUInt16LE(cursor));
    cursor += 2;
  }
  const biases = new Float32Array(rows * nGrp);
  for (let i = 0; i < biases.length; i += 1) {
    biases[i] = halfToFloat(buffer.readUInt16LE(cursor));
    cursor += 2;
  }
  const codes = buffer.subarray(cursor);
  const values = new Float32Array(rows * cols);
  for (let row = 0; row < rows; row += 1) {
    for (let group = 0; group < nGrp; group += 1) {
      const scale = scales[row * nGrp + group] ?? 0;
      const bias = biases[row * nGrp + group] ?? 0;
      for (let k = 0; k < groupSize; k += 1) {
        const byte = row * (cols / 2) + group * (groupSize / 2) + Math.floor(k / 2);
        const code = ((codes[byte] ?? 0) >>> (4 * (k % 2))) & 15;
        values[row * cols + group * groupSize + k] = code * scale + bias;
      }
    }
  }
  return values;
}

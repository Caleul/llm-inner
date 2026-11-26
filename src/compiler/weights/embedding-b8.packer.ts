import { closeSync, openSync, writeSync } from 'node:fs';
import { TensorIndex } from '../ir/tensor-index.dto';
import { floatToHalf, halfToFloat } from './half-float';
import { readSafetensorsRange } from './safetensors-range.reader';

const EMB8_MAGIC = 0x38424d45;
const HEADER_BYTES = 28;
const GROUP = 64;
const ALIGN = 256;

function align(value: number): number {
  return (value + ALIGN - 1) & ~(ALIGN - 1);
}

export interface EmbeddingB8Result {
  readonly rows: number;
  readonly cols: number;
  readonly bytes: number;
  readonly scaleOff: number;
}

export class EmbeddingB8Packer {
  static pack(index: TensorIndex, name: string, outPath: string): EmbeddingB8Result {
    const info = index.tensors.find((tensor) => tensor.name === name);
    if (info?.dtype !== 'BF16' || info.shape?.length !== 2) {
      throw new Error(`Expected a 2D BF16 tensor for "${name}"`);
    }
    const rows = info.shape[0] ?? 0;
    const cols = info.shape[1] ?? 0;
    if (cols % GROUP !== 0) {
      throw new Error(`Embedding cols must be a multiple of ${GROUP}`);
    }
    const nGrp = cols / GROUP;
    const dataOff = HEADER_BYTES;
    const scaleOff = align(dataOff + rows * cols);
    const scales = new Uint16Array(rows * nGrp);
    const fd = openSync(outPath, 'w');
    try {
      const header = Buffer.alloc(HEADER_BYTES);
      header.writeUInt32LE(EMB8_MAGIC, 0);
      header.writeUInt32LE(1, 4);
      header.writeUInt32LE(rows, 8);
      header.writeUInt32LE(cols, 12);
      header.writeUInt32LE(dataOff, 16);
      header.writeUInt32LE(scaleOff, 20);
      header.writeUInt32LE(GROUP, 24);
      writeSync(fd, header, 0, header.length, 0);

      const chunkRows = 4096;
      for (let row = 0; row < rows; row += chunkRows) {
        const count = Math.min(chunkRows, rows - row);
        const raw = readSafetensorsRange(index, name, row * cols * 2, count * cols * 2);
        const source = new Float32Array(count * cols);
        const sourceBits = new Uint32Array(source.buffer);
        for (let i = 0; i < sourceBits.length; i += 1) {
          sourceBits[i] = raw.readUInt16LE(i * 2) << 16;
        }
        const encoded = Buffer.allocUnsafe(count * cols);
        for (let r = 0; r < count; r += 1) {
          const rowBase = r * cols;
          for (let g = 0; g < nGrp; g += 1) {
            const base = rowBase + g * GROUP;
            let maxAbs = 0;
            for (let k = 0; k < GROUP; k += 1) {
              const abs = Math.abs(source[base + k] ?? 0);
              if (abs > maxAbs) {
                maxAbs = abs;
              }
            }
            const scaleBits = floatToHalf(maxAbs / 127);
            scales[(row + r) * nGrp + g] = scaleBits;
            const scale = halfToFloat(scaleBits);
            const inv = scale === 0 ? 0 : 1 / scale;
            for (let k = 0; k < GROUP; k += 1) {
              const value = Math.round((source[base + k] ?? 0) * inv);
              encoded[base + k] = Math.max(-127, Math.min(127, value)) & 0xff;
            }
          }
        }
        writeSync(fd, encoded, 0, encoded.length, dataOff + row * cols);
      }

      const pad = scaleOff - (dataOff + rows * cols);
      if (pad > 0) {
        writeSync(fd, Buffer.alloc(pad), 0, pad, dataOff + rows * cols);
      }
      const scaleBytes = Buffer.from(scales.buffer, scales.byteOffset, scales.byteLength);
      writeSync(fd, scaleBytes, 0, scaleBytes.length, scaleOff);
      return { rows, cols, bytes: scaleOff + scales.byteLength, scaleOff };
    } finally {
      closeSync(fd);
    }
  }
}

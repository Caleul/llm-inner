import { closeSync, openSync, writeSync } from 'node:fs';
import { TensorIndex } from '../../ir/tensor-index.dto';
import { floatToHalf } from '../half-float';
import { decodeRowsToF32 } from '../lmhead-i8-chunk';
import { readSafetensorsRange } from '../safetensors-range.reader';

export class EmbeddingF16Packer {
  static pack(index: TensorIndex, name: string, outPath: string): number {
    const info = index.tensors.find((tensor) => tensor.name === name);
    if (info?.shape.length !== 2) {
      throw new Error(`Expected a 2D tensor for "${name}"`);
    }
    const rows = info.shape[0] ?? 0;
    const cols = info.shape[1] ?? 0;
    const elemBytes = info.dtype === 'F32' ? 4 : 2;
    const fd = openSync(outPath, 'w');
    try {
      let pos = 0;
      for (let r0 = 0; r0 < rows; r0 += 4096) {
        const count = Math.min(4096, rows - r0);
        const raw = readSafetensorsRange(
          index,
          name,
          r0 * cols * elemBytes,
          count * cols * elemBytes,
        );
        const values = decodeRowsToF32(raw, info.dtype, count * cols);
        const out = Buffer.allocUnsafe(count * cols * 2);
        for (let i = 0; i < values.length; i += 1) {
          out.writeUInt16LE(floatToHalf(values[i] ?? 0), i * 2);
        }
        writeSync(fd, out, 0, out.length, pos);
        pos += out.length;
      }
      return pos;
    } finally {
      closeSync(fd);
    }
  }
}

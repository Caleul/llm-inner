import { closeSync, openSync, writeSync } from 'node:fs';
import { TensorIndex } from '../../ir/tensor-index.dto';
import { floatToHalf } from '../half-float';
import { decodeRowsToF32 } from '../lmhead-i8-chunk';
import { readSafetensorsRange } from '../safetensors-range.reader';
import { fitQpackCodebook } from './qpack-codebook';
import { encodeQpackRow } from './qpack-codec';
import { qpackDataOff, qpackLevels, qpackRowBytes, writeQpackHeader } from './qpack-format';
import { collectTensorSamples } from './qpack-sampler';

const CHUNK_ROWS = 4096;

export class QpackEmbeddingPacker {
  static pack(index: TensorIndex, outPath: string, bits: 2 | 3 | 4 | 5 | 6): number {
    const names = ['model.language_model.embed_tokens.weight', 'model.embed_tokens.weight'];
    const name = names.find((candidate) => index.tensors.some((t) => t.name === candidate));
    if (!name) {
      throw new Error(`Missing embedding tensor (${names.join(', ')})`);
    }
    const info = index.tensors.find((tensor) => tensor.name === name);
    if (info?.shape.length !== 2) {
      throw new Error(`Expected 2D embedding "${name}"`);
    }
    const rows = info.shape[0] ?? 0;
    const cols = info.shape[1] ?? 0;
    const levels = qpackLevels(bits);
    const centers = fitQpackCodebook(
      levels,
      collectTensorSamples(index, name, info.dtype, rows, cols),
    );
    const dataOff = qpackDataOff(bits);
    const rowBytes = qpackRowBytes(cols, bits);
    const out = Buffer.alloc(dataOff + rows * rowBytes);
    writeQpackHeader(out, {
      rows,
      cols,
      bits,
      levels,
      totalPacked: 0,
      cbOff: 64,
      dataOff,
      fineCOff: 0,
      fineOffOff: 0,
      tokIdsOff: 0,
      flags: 0,
      rowBytes,
    });
    for (let c = 0; c < levels; c += 1) {
      out.writeUInt16LE(floatToHalf(centers[c] ?? 0), 64 + c * 2);
    }
    const elemBytes = info.dtype === 'F32' ? 4 : 2;
    for (let r0 = 0; r0 < rows; r0 += CHUNK_ROWS) {
      const count = Math.min(CHUNK_ROWS, rows - r0);
      const raw = readSafetensorsRange(
        index,
        name,
        r0 * cols * elemBytes,
        count * cols * elemBytes,
      );
      const values = decodeRowsToF32(raw, info.dtype, count * cols);
      for (let r = 0; r < count; r += 1) {
        encodeQpackRow(values, r * cols, cols, bits, centers, out, dataOff + (r0 + r) * rowBytes);
      }
    }
    const fd = openSync(outPath, 'w');
    try {
      writeSync(fd, out, 0, out.length, 0);
    } finally {
      closeSync(fd);
    }
    return out.length;
  }
}

import { closeSync, openSync, writeSync } from 'node:fs';
import { ModelSpec } from '../../ir/model-spec.dto';
import { TensorIndex } from '../../ir/tensor-index.dto';
import { floatToHalf } from '../half-float';
import { resolveLmHeadTensor } from '../lmhead-exact-i8.packer';
import { decodeRowsToF32 } from '../lmhead-i8-chunk';
import { readSafetensorsRange } from '../safetensors-range.reader';
import { writeFineClusters, writeTokenIds } from './qpack-clusters';
import { fitQpackCodebook } from './qpack-codebook';
import { encodeQpackRow } from './qpack-codec';
import {
  QPACK_FLAG_CLUSTERED,
  qpackDataOff,
  qpackLevels,
  qpackRowBytes,
  writeQpackHeader,
} from './qpack-format';
import { collectTensorSamples } from './qpack-sampler';

const CHUNK_ROWS = 2048;

const align16 = (value: number): number => (value + 15) & ~15;

export class QpackLmHeadPacker {
  static pack(
    index: TensorIndex,
    spec: ModelSpec,
    outPath: string,
    bits: 2 | 3 | 4 | 5 | 6,
  ): number {
    const name = resolveLmHeadTensor(index, spec);
    const info = index.tensors.find((tensor) => tensor.name === name);
    if (info?.shape.length !== 2) {
      throw new Error(`Expected 2D lm_head "${name}"`);
    }
    const rows = info.shape[0] ?? 0;
    const cols = info.shape[1] ?? 0;
    const cFine = spec.quantization.mipsFineClusters;
    const levels = qpackLevels(bits);
    const centers = fitQpackCodebook(
      levels,
      collectTensorSamples(index, name, info.dtype, rows, cols),
    );
    const dataOff = qpackDataOff(bits);
    const rowBytes = qpackRowBytes(cols, bits);
    const fineCOff = align16(dataOff + rows * rowBytes);
    const fineOffOff = fineCOff + cFine * cols * 2;
    const tokIdsOff = fineOffOff + (cFine + 1) * 4;
    const total = tokIdsOff + rows * 4;
    const out = Buffer.alloc(total);
    writeQpackHeader(out, {
      rows,
      cols,
      bits,
      levels,
      totalPacked: rows,
      cbOff: 64,
      dataOff,
      fineCOff,
      fineOffOff,
      tokIdsOff,
      flags: QPACK_FLAG_CLUSTERED,
      rowBytes,
    });
    for (let c = 0; c < levels; c += 1) {
      out.writeUInt16LE(floatToHalf(centers[c] ?? 0), 64 + c * 2);
    }
    const fineAcc = new Float64Array(cFine * cols);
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
        const tid = r0 + r;
        const c = Math.min(cFine - 1, Math.floor((tid * cFine) / rows));
        encodeQpackRow(values, r * cols, cols, bits, centers, out, dataOff + tid * rowBytes);
        for (let d = 0; d < cols; d += 1) {
          fineAcc[c * cols + d] = (fineAcc[c * cols + d] ?? 0) + (values[r * cols + d] ?? 0);
        }
      }
    }
    writeFineClusters(out, fineAcc, cFine, rows, cols, fineCOff, fineOffOff);
    writeTokenIds(out, rows, tokIdsOff);
    const fd = openSync(outPath, 'w');
    try {
      writeSync(fd, out, 0, out.length, 0);
    } finally {
      closeSync(fd);
    }
    return out.length;
  }
}

import { closeSync, openSync, writeSync } from 'node:fs';
import { ModelSpec } from '../ir/model-spec.dto';
import { TensorIndex } from '../ir/tensor-index.dto';
import { floatToHalf } from './half-float';
import { decodeRowsToF32, quantizeLmHeadChunk } from './lmhead-i8-chunk';
import { readSafetensorsRange } from './safetensors-range.reader';

const LM8_MAGIC = 0x4c4d3831;
const CHUNK_ROWS = 4096;

export function resolveLmHeadTensor(index: TensorIndex, spec: ModelSpec): string {
  const candidates = spec.tieWordEmbeddings
    ? ['lm_head.weight', 'model.language_model.embed_tokens.weight', 'model.embed_tokens.weight']
    : ['lm_head.weight'];
  const found = candidates.find((name) => index.tensors.some((t) => t.name === name));
  if (!found) {
    throw new Error(`Missing lm_head tensor (${candidates.join(', ')})`);
  }
  return found;
}

export class LmHeadExactI8Packer {
  static pack(index: TensorIndex, spec: ModelSpec, outPath: string): number {
    const name = resolveLmHeadTensor(index, spec);
    const info = index.tensors.find((t) => t.name === name);
    if (info?.shape.length !== 2) {
      throw new Error(`Expected 2D lm_head "${name}"`);
    }
    const [rows = 0, cols = 0] = info.shape;
    const cFine = spec.quantization.mipsFineClusters;
    const elemBytes = info.dtype === 'F32' ? 4 : 2;
    const scales = new Float32Array(rows);
    const fineC = new Uint16Array(cFine * cols);
    const fineAcc = new Float64Array(cFine * cols);
    const fineOff = Uint32Array.from({ length: cFine + 1 }, (_, c) =>
      Math.floor((c * rows) / cFine),
    );
    const tokIds = Uint32Array.from({ length: rows }, (_, r) => r);
    const fd = openSync(outPath, 'w');
    try {
      const hdr = Buffer.alloc(32);
      hdr.writeUInt32LE(LM8_MAGIC, 0);
      hdr.writeUInt32LE(rows, 4);
      hdr.writeUInt32LE(cols, 8);
      hdr.writeUInt32LE(cFine, 12);
      hdr.writeUInt32LE(rows, 16);
      writeSync(fd, hdr, 0, hdr.length, 0);
      let pos = hdr.length;
      for (let r0 = 0; r0 < rows; r0 += CHUNK_ROWS) {
        const cnt = Math.min(CHUNK_ROWS, rows - r0);
        const raw = readSafetensorsRange(
          index,
          name,
          r0 * cols * elemBytes,
          cnt * cols * elemBytes,
        );
        const f32 = decodeRowsToF32(raw, info.dtype, cnt * cols);
        const enc = quantizeLmHeadChunk(f32, r0, cnt, rows, cols, cFine, scales, fineAcc);
        writeSync(fd, enc, 0, enc.length, pos);
        pos += enc.length;
      }
      for (let c = 0; c < cFine; c += 1) {
        const sz = Math.max(1, (fineOff[c + 1] ?? 0) - (fineOff[c] ?? 0));
        for (let d = 0; d < cols; d += 1) {
          fineC[c * cols + d] = floatToHalf((fineAcc[c * cols + d] ?? 0) / sz);
        }
      }
      for (const arr of [scales, fineC, fineOff, tokIds]) {
        const buf = Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength);
        writeSync(fd, buf, 0, buf.length, pos);
        pos += buf.length;
      }
      return pos;
    } finally {
      closeSync(fd);
    }
  }
}

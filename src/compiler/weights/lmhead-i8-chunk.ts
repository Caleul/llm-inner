import { halfToFloat } from './half-float';

export function decodeRowsToF32(raw: Buffer, dtype: string, count: number): Float32Array {
  const out = new Float32Array(count);
  if (dtype === 'BF16') {
    const bits = new Uint32Array(out.buffer);
    for (let i = 0; i < count; i += 1) {
      bits[i] = raw.readUInt16LE(i * 2) << 16;
    }
  } else if (dtype === 'F16') {
    for (let i = 0; i < count; i += 1) {
      out[i] = halfToFloat(raw.readUInt16LE(i * 2));
    }
  } else if (dtype === 'F32') {
    for (let i = 0; i < count; i += 1) {
      out[i] = raw.readFloatLE(i * 4);
    }
  } else {
    throw new Error(`Unsupported lm_head dtype: ${dtype}`);
  }
  return out;
}

export function quantizeLmHeadChunk(
  f32: Float32Array,
  r0: number,
  cnt: number,
  rows: number,
  cols: number,
  cFine: number,
  scales: Float32Array,
  fineAcc: Float64Array,
): Buffer {
  const enc = Buffer.allocUnsafe(cnt * cols);
  for (let r = 0; r < cnt; r += 1) {
    const tid = r0 + r;
    const cBase = Math.min(cFine - 1, Math.floor((tid * cFine) / rows)) * cols;
    const base = r * cols;
    let mx = 1e-8;
    for (let d = 0; d < cols; d += 1) {
      mx = Math.max(mx, Math.abs(f32[base + d] ?? 0));
    }
    scales[tid] = mx / 127;
    const inv = 127 / mx;
    for (let d = 0; d < cols; d += 1) {
      const v = f32[base + d] ?? 0;
      enc[base + d] = Math.max(-127, Math.min(127, Math.round(v * inv))) & 0xff;
      fineAcc[cBase + d] = (fineAcc[cBase + d] ?? 0) + v;
    }
  }
  return enc;
}

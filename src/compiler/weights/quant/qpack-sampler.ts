import { TensorIndex } from '../../ir/tensor-index.dto';
import { decodeRowsToF32 } from '../lmhead-i8-chunk';
import { readSafetensorsRange } from '../safetensors-range.reader';

export function collectTensorSamples(
  index: TensorIndex,
  name: string,
  dtype: string,
  rows: number,
  cols: number,
  maxRows = 512,
): Float32Array {
  const sampleRows = Math.min(rows, maxRows);
  const elemBytes = dtype === 'F32' ? 4 : 2;
  const raw = readSafetensorsRange(index, name, 0, sampleRows * cols * elemBytes);
  const values = decodeRowsToF32(raw, dtype, sampleRows * cols);
  const totalGroups = (sampleRows * cols) / 64;
  const stride = Math.max(1, Math.floor(totalGroups / 1024));
  const out = new Float32Array(Math.min(65_536, Math.ceil(totalGroups / stride) * 64));
  let cursor = 0;
  for (let g = 0; g < totalGroups && cursor + 64 <= out.length; g += stride) {
    const base = g * 64;
    let maxAbs = 0;
    for (let k = 0; k < 64; k += 1) {
      maxAbs = Math.max(maxAbs, Math.abs(values[base + k] ?? 0));
    }
    const inv = maxAbs === 0 ? 0 : 1 / maxAbs;
    for (let k = 0; k < 64; k += 1) {
      out[cursor] = (values[base + k] ?? 0) * inv;
      cursor += 1;
    }
  }
  return out.subarray(0, cursor);
}

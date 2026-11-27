import { ModelSpec } from '../../ir/model-spec.dto';
import { TensorIndex } from '../../ir/tensor-index.dto';
import { LmHeadExactI8Packer } from '../lmhead-exact-i8.packer';
import { QpackLmHeadPacker } from './qpack-lmhead.packer';

export interface PackedLmHead {
  readonly file: string;
  readonly bytes: number;
}

export function packLmHead(
  index: TensorIndex,
  spec: ModelSpec,
  pathFor: (name: string) => string,
): PackedLmHead {
  const format = spec.quantization.lmHeadFormat;
  if (format === 'exact_i8') {
    return {
      file: 'lm_head_exact_i8.bin',
      bytes: LmHeadExactI8Packer.pack(index, spec, pathFor('lm_head_exact_i8.bin')),
    };
  }
  const bits =
    format === 'qpack_q6'
      ? 6
      : format === 'qpack_q5'
        ? 5
        : format === 'qpack_q4'
          ? 4
          : format === 'qpack_q3'
            ? 3
            : format === 'qpack_q2'
              ? 2
              : 0;
  if (!bits) {
    throw new Error(`Unsupported lm_head codec "${format}" for packing`);
  }
  return {
    file: 'lm_head_qpack.bin',
    bytes: QpackLmHeadPacker.pack(index, spec, pathFor('lm_head_qpack.bin'), bits),
  };
}

export const lmHeadEntryFor = (spec: ModelSpec): string =>
  spec.quantization.lmHeadFormat === 'exact_i8' ? 'lm_head_exact_i8.bin' : 'lm_head_qpack.bin';

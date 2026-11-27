import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { ModelSpec } from '../../ir/model-spec.dto';
import { TensorIndex } from '../../ir/tensor-index.dto';
import { EmbeddingB8Packer } from '../embedding-b8.packer';
import { copyLmwEntry } from '../lmw-copy';
import { readLmwToc } from '../lmw-toc';
import { EmbeddingF16Packer } from './embedding-f16.packer';
import { QpackEmbeddingPacker } from './qpack-embedding.packer';

export interface EmbeddingPackResult {
  readonly file: string;
  readonly bytes: number;
}

function hasEntry(bundle: string, name: string): boolean {
  return Boolean(bundle) && existsSync(bundle) && readLmwToc(bundle).some((e) => e.name === name);
}

export function packEmbeddingMatrix(
  index: TensorIndex,
  spec: ModelSpec,
  outDir: string,
  sourceBundle: string,
): EmbeddingPackResult {
  const format = spec.quantization.embedFormat;
  const name = ['model.language_model.embed_tokens.weight', 'model.embed_tokens.weight'].find(
    (candidate) => index.tensors.some((t) => t.name === candidate),
  );
  if (!name) {
    throw new Error('Missing embedding tensor');
  }
  if (format === 'b8') {
    const file = 'embed_i8.bin';
    return { file, bytes: EmbeddingB8Packer.pack(index, name, join(outDir, file)).bytes };
  }
  if (format === 'f16') {
    const file = 'embed_fp16.bin';
    if (hasEntry(sourceBundle, file)) {
      return { file, bytes: copyLmwEntry(sourceBundle, file, join(outDir, file)) };
    }
    return { file, bytes: EmbeddingF16Packer.pack(index, name, join(outDir, file)) };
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
    throw new Error(`Unsupported embedding codec "${format}" for packing`);
  }
  const file = 'embed_qpack.bin';
  return { file, bytes: QpackEmbeddingPacker.pack(index, join(outDir, file), bits) };
}

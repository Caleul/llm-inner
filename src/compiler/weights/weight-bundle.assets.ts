import { join } from 'node:path';
import { BpeBinarySerializer } from '../codegen/bpe-binary.serializer';
import { ChatPrefixBuilder } from '../codegen/chat-prefix.builder';
import { VocabDecodeSerializer } from '../codegen/vocab-decode.serializer';
import { ModelSpec } from '../ir/model-spec.dto';
import { TensorIndex } from '../ir/tensor-index.dto';
import { packEmbeddingMatrix } from './quant/embedding-packer';

export interface TokenizerAssetSizes {
  readonly bpeBytes: number;
  readonly vocabBytes: number;
  readonly chatPrefixBytes: number;
}

export function packTokenizerAssets(
  spec: ModelSpec,
  tokenizerPath: string,
  outDir: string,
): TokenizerAssetSizes {
  const { chatTemplate, vocabSize } = spec;
  return {
    bpeBytes: BpeBinarySerializer.serializeFile(
      tokenizerPath,
      chatTemplate,
      join(outDir, 'bpe_encoder.bin'),
      spec.tokenizer,
    ),
    vocabBytes: VocabDecodeSerializer.serializeFile(
      tokenizerPath,
      vocabSize,
      join(outDir, 'vocab_decode.bin'),
    ),
    chatPrefixBytes: ChatPrefixBuilder.serialize(
      spec,
      tokenizerPath,
      join(outDir, 'chat_prefixes.bin'),
    ),
  };
}

export function packEmbedding(
  index: TensorIndex,
  spec: ModelSpec,
  outDir: string,
  sourceBundle: string,
): number {
  return packEmbeddingMatrix(index, spec, outDir, sourceBundle).bytes;
}

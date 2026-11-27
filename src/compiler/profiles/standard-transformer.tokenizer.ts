import { LLAMA3_PRE_TOKENIZER, QWEN2_PRE_TOKENIZER } from '../../shared/tokenizer-patterns';
import { TokenizerSpec } from '../ir/tokenizer-spec.dto';

export function standardTokenizerFor(modelType: string): TokenizerSpec {
  if (modelType.startsWith('qwen')) {
    return {
      kind: 'hf-bpe',
      preTokenizerId: 'qwen2',
      preTokenizerPattern: QWEN2_PRE_TOKENIZER,
      normalizer: 'NFC',
      byteFallback: true,
    };
  }
  return {
    kind: 'hf-bpe',
    preTokenizerId: 'llama3',
    preTokenizerPattern: LLAMA3_PRE_TOKENIZER,
    normalizer: modelType === 'llama' ? 'none' : 'NFC',
    byteFallback: true,
  };
}

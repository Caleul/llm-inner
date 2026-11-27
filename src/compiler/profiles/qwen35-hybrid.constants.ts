import { QWEN2_PRE_TOKENIZER } from '../../shared/tokenizer-patterns';
import type { TokenizerSpec } from '../ir/tokenizer-spec.dto';
import type { TuningSpec } from '../ir/tuning.dto';

export const QWEN35_TOOL_PROTOCOL = 'qwen_xml' as const;

export const QWEN35_TOKENIZER: TokenizerSpec = {
  kind: 'hf-bpe',
  preTokenizerId: 'qwen2',
  preTokenizerPattern: QWEN2_PRE_TOKENIZER,
  normalizer: 'NFC',
  byteFallback: true,
};

export const QWEN35_TUNING: TuningSpec = {
  mode: 'hybrid',
  lmhead: 'exact_i8',
  maxCtx: 8192,
  prefillB: 256,
  prefixCache: 2,
  prewarmEffort: 'lazy',
  options: {},
};

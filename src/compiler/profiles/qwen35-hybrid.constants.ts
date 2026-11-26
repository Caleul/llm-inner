import { QWEN2_PRE_TOKENIZER } from '../../shared/tokenizer-patterns';
import type { TokenizerSpec } from '../ir/tokenizer-spec.dto';
import type { TuningSpec } from '../ir/tuning.dto';

export const QWEN35_TOOL_PROTOCOL = 'qwen_xml' as const;

export const QWEN35_TOKENIZER: TokenizerSpec = {
  kind: 'hf-bpe',
  preTokenizerPattern: QWEN2_PRE_TOKENIZER,
  byteFallback: true,
};

export const QWEN35_TUNING: TuningSpec = {
  mode: 'mtp3',
  lmhead: 'exact_i8',
  maxCtx: 8192,
  prefillB: 256,
  prefixCache: 5,
  prewarmEffort: 'lazy',
  options: {},
};

import { z } from 'zod';

export const PRE_TOKENIZER_IDS = ['qwen2', 'llama3', 'custom', 'none'] as const;
export const NORMALIZER_IDS = ['none', 'NFC', 'NFKC'] as const;

export const TokenizerSpecSchema = z.object({
  kind: z.literal('hf-bpe').default('hf-bpe'),
  preTokenizerId: z.enum(PRE_TOKENIZER_IDS).optional(),
  preTokenizerPattern: z.string().min(1).optional(),
  normalizer: z.enum(NORMALIZER_IDS).default('NFC'),
  byteFallback: z.boolean().default(true),
});
export type TokenizerSpec = z.infer<typeof TokenizerSpecSchema>;

export const ArtifactTokenizerSchema = TokenizerSpecSchema.extend({
  path: z.string().min(1),
  /** LMW1 entry that holds the single binary tokenizer (weights bundle). */
  entry: z.string().min(1).optional(),
  /** Optional JSON fallback shipped only with --tokenizer-json. */
  fallbackPath: z.string().min(1).optional(),
  specPath: z.string().min(1).optional(),
});
export type ArtifactTokenizer = z.infer<typeof ArtifactTokenizerSchema>;

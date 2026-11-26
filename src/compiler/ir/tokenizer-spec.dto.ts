import { z } from 'zod';

export const TokenizerSpecSchema = z.object({
  kind: z.literal('hf-bpe').default('hf-bpe'),
  preTokenizerPattern: z.string().min(1).optional(),
  byteFallback: z.boolean().default(true),
});
export type TokenizerSpec = z.infer<typeof TokenizerSpecSchema>;

export const ArtifactTokenizerSchema = TokenizerSpecSchema.extend({
  path: z.string().min(1),
  specPath: z.string().min(1).optional(),
});
export type ArtifactTokenizer = z.infer<typeof ArtifactTokenizerSchema>;

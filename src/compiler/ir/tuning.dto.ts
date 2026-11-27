import { z } from 'zod';
import { CompilerExperimentsSpecSchema } from './experiments.dto';

export const TuningValueSchema = z.union([z.string(), z.number(), z.boolean()]);
export type TuningValue = z.infer<typeof TuningValueSchema>;

export const DELTA_MODES = ['wy', 'seq'] as const;
export type DeltaMode = (typeof DELTA_MODES)[number];

export const TuningSpecSchema = z.object({
  mode: z.string().min(1).optional(),
  lmhead: z.string().min(1).optional(),
  deltaMode: z.enum(DELTA_MODES).optional(),
  epilogueFusion: z.boolean().optional(),
  aotZeroUlp: z.boolean().optional(),
  maxCtx: z.number().int().positive().optional(),
  prefillB: z.number().int().positive().optional(),
  prefixCache: z.number().int().nonnegative().optional(),
  prewarmEffort: z.string().min(1).optional(),
  mlock: z.boolean().optional(),
  mlockKv: z.boolean().optional(),
  kvLiveInt8: z.boolean().optional(),
  experiments: CompilerExperimentsSpecSchema.optional(),
  options: z.record(z.string(), TuningValueSchema).default({}),
});
export type TuningSpec = z.infer<typeof TuningSpecSchema>;

import { z } from 'zod';
import { DELTA_MODES } from '../ir/tuning.dto';

export const ENGINE_MODES = [
  'base',
  'mtp3',
  'mtp4',
  'adaptive',
  'tree6',
  'tree8',
  'mtp_auto',
  'hybrid',
] as const;
export type EngineMode = (typeof ENGINE_MODES)[number];

export const LMHEAD_MODES = ['exact_i8', 'mips_i8', 'auto'] as const;
export type LmHeadMode = (typeof LMHEAD_MODES)[number];

export const RunConfigSchema = z.object({
  artifactDir: z.string().min(1),
  mode: z.string().min(1).default('base'),
  lmhead: z.string().min(1).default('exact_i8'),
  deltaMode: z.enum(DELTA_MODES).default('wy'),
  epilogue: z.boolean().default(true),
  mipsK: z.number().int().min(1).max(64).default(24),
  ngram: z.boolean().default(true),
  mitchell: z.boolean().default(true),
  mlock: z.boolean().default(false),
  conf: z.number().finite().min(0).default(2.0),
  adaptMax: z.number().int().min(1).max(5).default(5),
  prefillB: z.number().int().min(1).max(512).default(256),
  genTokens: z.number().int().min(1).max(256).default(128),
  promptIndex: z.number().int().min(0).optional(),
  profile: z.boolean().default(false),
  outPath: z.string().min(1).optional(),
  verifyBaselinePath: z.string().min(1).optional(),
  rebuild: z.boolean().default(false),
  options: z.record(z.string(), z.union([z.string(), z.number(), z.boolean()])).default({}),
});
export type RunConfig = z.infer<typeof RunConfigSchema>;

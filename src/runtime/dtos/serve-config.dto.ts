import { z } from 'zod';

export * from './openai.dto';

export const ServeConfigSchema = z.object({
  artifactDir: z.string().min(1),
  host: z.string().min(1).default('127.0.0.1'),
  port: z.number().int().min(1).max(65535).default(8080),
  mode: z.string().min(1).default('base'),
  lmhead: z.string().min(1).default('exact_i8'),
  maxCtx: z.number().int().min(256).max(16384).default(8192),
  prefillB: z.number().int().min(1).max(512).default(256),
  prefixCache: z.number().int().min(0).max(16).default(0),
  prewarmEffort: z.enum(['lazy', 'eager', 'off']).default('off'),
  modelNameOverride: z.string().min(1).optional(),
  rebuild: z.boolean().default(false),
  enableThinking: z.boolean().default(false),
  mlock: z.boolean().default(false),
  mlockKv: z.boolean().default(false),
  options: z.record(z.string(), z.union([z.string(), z.number(), z.boolean()])).default({}),
});
export type ServeConfig = z.infer<typeof ServeConfigSchema>;

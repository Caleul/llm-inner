import { z } from 'zod';
import { ENGINE_MODES, LMHEAD_MODES } from '../../compiler/toolchain/run-config.dto';

export const PromptBenchmarkSchema = z.object({
  name: z.string().min(1),
  tokenHash: z.string().regex(/^0x[0-9a-fA-F]{8}$/),
  decodeMs: z.number().nonnegative(),
  decodeMsPerTok: z.number().nonnegative(),
  decodeTokSec: z.number().nonnegative(),
  verSteps: z.number().int().nonnegative(),
  meanTokPerStep: z.number().nonnegative(),
  mtpAcc: z.number().int().nonnegative(),
  mtpProp: z.number().int().nonnegative(),
  ngAcc: z.number().int().nonnegative(),
  ngProp: z.number().int().nonnegative(),
  altWins: z.number().int().nonnegative(),
  verMsPerStep: z.number().nonnegative(),
  mtpMsPerStep: z.number().nonnegative(),
  generatedText: z.string(),
});
export type PromptBenchmark = z.infer<typeof PromptBenchmarkSchema>;

export const BenchmarkSummarySchema = z.object({
  avgMsPerTok: z.number().nonnegative(),
  avgTokSec: z.number().nonnegative(),
  meanTokPerStep: z.number().nonnegative(),
  verMsPerStep: z.number().nonnegative(),
  mtpMsPerStep: z.number().nonnegative(),
  altWins: z.number().int().nonnegative(),
  effReadGBPerTok: z.number().nonnegative(),
  rssGB: z.number().nonnegative(),
});
export type BenchmarkSummary = z.infer<typeof BenchmarkSummarySchema>;

export const BenchmarkReportSchema = z.object({
  mode: z.enum(ENGINE_MODES),
  lmhead: z.enum(LMHEAD_MODES),
  mipsK: z.number().int().min(1).max(64),
  useNgram: z.number().int().min(0).max(1),
  confThresh: z.number().finite(),
  genTokens: z.number().int().min(1),
  prompts: z.array(PromptBenchmarkSchema),
  summary: BenchmarkSummarySchema,
});
export type BenchmarkReport = z.infer<typeof BenchmarkReportSchema>;

export interface BitExactMismatch {
  readonly promptName: string;
  readonly expectedHash: string;
  readonly actualHash: string | null;
}

export interface BitExactResult {
  readonly exact: boolean;
  readonly matched: number;
  readonly total: number;
  readonly mismatches: readonly BitExactMismatch[];
}

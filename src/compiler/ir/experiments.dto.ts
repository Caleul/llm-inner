import { z } from 'zod';

export const COLLAPSE_STRATEGIES = ['ridge_ls', 'affine_taylor', 'identity_residual'] as const;
export type CollapseStrategy = (typeof COLLAPSE_STRATEGIES)[number];

export const PWL_ACTIVATION_MODES = [
  'exact_silu',
  'pwl_3seg',
  'pwl_5seg',
  'hard_swish',
  'relu_approx',
] as const;
export type PwlActivationMode = (typeof PWL_ACTIVATION_MODES)[number];

export const LayerPairSchema = z.tuple([
  z.number().int().nonnegative(),
  z.number().int().nonnegative(),
]);
export type LayerPair = z.infer<typeof LayerPairSchema>;

export const CrossLayerCollapseConfigSchema = z.object({
  enabled: z.boolean().default(false),
  strategy: z.enum(COLLAPSE_STRATEGIES).default('ridge_ls'),
  layerPairs: z.array(LayerPairSchema).default([]),
  startLayerRatio: z.number().min(0).max(1).default(0.5),
  maxCollapsedPairs: z.number().int().nonnegative().default(4),
  regularization: z.number().positive().default(1e-3),
  maxErrorThreshold: z.number().positive().default(0.15),
});
export type CrossLayerCollapseConfig = z.infer<typeof CrossLayerCollapseConfigSchema>;

export const VerticalSramMegablockConfigSchema = z.object({
  enabled: z.boolean().default(false),
  blockDepth: z.number().int().min(1).max(8).default(2),
  activationMode: z.enum(PWL_ACTIVATION_MODES).default('pwl_3seg'),
  sramBudgetKb: z.number().int().positive().default(96),
  useTensorCores: z.boolean().default(true),
});
export type VerticalSramMegablockConfig = z.infer<typeof VerticalSramMegablockConfigSchema>;

export const WideTreeSupermatrixConfigSchema = z.object({
  enabled: z.boolean().default(false),
  maxVerifyBatch: z.number().int().min(1).max(64).default(16),
  treeWidth: z.number().int().min(1).max(32).default(4),
  treeDepth: z.number().int().min(1).max(16).default(4),
  horizontalFusion: z.boolean().default(true),
  exactArithmetic: z.boolean().default(true),
});
export type WideTreeSupermatrixConfig = z.infer<typeof WideTreeSupermatrixConfigSchema>;

export const CompilerExperimentsSpecSchema = z.object({
  crossLayerCollapse: CrossLayerCollapseConfigSchema.optional(),
  verticalSramMegablock: VerticalSramMegablockConfigSchema.optional(),
  wideTreeSupermatrix: WideTreeSupermatrixConfigSchema.optional(),
});
export type CompilerExperimentsSpec = z.infer<typeof CompilerExperimentsSpecSchema>;

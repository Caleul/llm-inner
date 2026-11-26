import { z } from 'zod';
import { LAYER_TYPES } from './model-spec.dto';

export const CollapsedLayerPairPlanSchema = z.object({
  firstLayer: z.number().int().nonnegative(),
  secondLayer: z.number().int().nonnegative(),
  kind: z.enum(LAYER_TYPES),
  strategy: z.string().min(1),
  calibrationRegularization: z.number().positive(),
  estimatedDispatchReduction: z.number().int().nonnegative(),
});
export type CollapsedLayerPairPlan = z.infer<typeof CollapsedLayerPairPlanSchema>;

export const VerticalMegablockPlanSchema = z.object({
  startLayer: z.number().int().nonnegative(),
  endLayer: z.number().int().nonnegative(),
  depth: z.number().int().positive(),
  activationMode: z.string().min(1),
  estimatedSramBytes: z.number().int().nonnegative(),
  fitsInSram: z.boolean(),
});
export type VerticalMegablockPlan = z.infer<typeof VerticalMegablockPlanSchema>;

export const HorizontalSuperMatrixPlanSchema = z.object({
  groupName: z.string().min(1),
  layerKind: z.enum(LAYER_TYPES),
  fusedProjections: z.array(z.string().min(1)).min(2),
  totalOutRows: z.number().int().positive(),
  inCols: z.number().int().positive(),
  dispatchSavingsPerLayer: z.number().int().nonnegative(),
});
export type HorizontalSuperMatrixPlan = z.infer<typeof HorizontalSuperMatrixPlanSchema>;

export const LoweringPlanSchema = z.object({
  backendId: z.string().min(1),
  modelSlug: z.string().min(1),
  collapsedPairs: z.array(CollapsedLayerPairPlanSchema).default([]),
  megablocks: z.array(VerticalMegablockPlanSchema).default([]),
  superMatrices: z.array(HorizontalSuperMatrixPlanSchema).default([]),
  maxVerifyBatch: z.number().int().min(1).max(64).default(8),
  treeWidth: z.number().int().min(1).max(32).default(2),
  treeDepth: z.number().int().min(1).max(16).default(4),
  horizontalFusionEnabled: z.boolean().default(false),
  exactArithmetic: z.boolean().default(true),
  defines: z.record(z.string(), z.union([z.string(), z.number()])).default({}),
  diagnostics: z.array(z.string()).default([]),
});
export type LoweringPlan = z.infer<typeof LoweringPlanSchema>;

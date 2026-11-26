import { z } from 'zod';

export const TensorInfoSchema = z.object({
  name: z.string().min(1),
  shard: z.string().min(1),
  dtype: z.string().min(1),
  shape: z.array(z.number().int().nonnegative()),
  dataOffsets: z.tuple([z.number().int().nonnegative(), z.number().int().nonnegative()]),
});
export type TensorInfo = z.infer<typeof TensorInfoSchema>;

export const TensorIndexSchema = z.object({
  checkpointDir: z.string().min(1),
  tensorCount: z.number().int().nonnegative(),
  shardCount: z.number().int().nonnegative(),
  tensors: z.array(TensorInfoSchema),
});
export type TensorIndex = z.infer<typeof TensorIndexSchema>;

export const TensorIndexSummarySchema = z.object({
  tensorCount: z.number().int().nonnegative(),
  shardCount: z.number().int().nonnegative(),
  dtypes: z.record(z.string(), z.number().int().nonnegative()),
});
export type TensorIndexSummary = z.infer<typeof TensorIndexSummarySchema>;

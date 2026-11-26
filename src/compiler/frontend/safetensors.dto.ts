import { z } from 'zod';

export const SafetensorsHeaderEntrySchema = z.object({
  dtype: z.string().min(1),
  shape: z.array(z.number().int().nonnegative()),
  data_offsets: z.tuple([z.number().int().nonnegative(), z.number().int().nonnegative()]),
});
export type SafetensorsHeaderEntry = z.infer<typeof SafetensorsHeaderEntrySchema>;

export const SafetensorsHeaderSchema = z.record(
  z.string(),
  SafetensorsHeaderEntrySchema.optional(),
);
export type SafetensorsHeader = z.infer<typeof SafetensorsHeaderSchema>;

export const SafetensorsIndexFileSchema = z.object({
  metadata: z.record(z.string(), z.unknown()).optional(),
  weight_map: z.record(z.string(), z.string().min(1)),
});
export type SafetensorsIndexFile = z.infer<typeof SafetensorsIndexFileSchema>;

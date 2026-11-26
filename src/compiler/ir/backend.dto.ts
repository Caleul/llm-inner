import { z } from 'zod';

export const BackendCapabilitiesSchema = z.object({
  dtypes: z.array(z.string().min(1)).default([]),
  flashAttention: z.boolean().default(false),
  deltanet: z.boolean().default(false),
  mtp: z.boolean().default(false),
  maxCtx: z.number().int().positive().optional(),
});
export type BackendCapabilities = z.infer<typeof BackendCapabilitiesSchema>;

export const BackendDescriptorSchema = z.object({
  id: z.string().min(1),
  target: z.string().min(1),
  capabilities: BackendCapabilitiesSchema,
  kernelPlan: z.array(z.string().min(1)).default([]),
});
export type BackendDescriptor = z.infer<typeof BackendDescriptorSchema>;

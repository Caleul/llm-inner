import { z } from 'zod';

const RopeParametersSchema = z
  .object({
    rope_theta: z.number().positive().optional(),
    partial_rotary_factor: z.number().gt(0).lte(1).optional(),
  })
  .passthrough();

export const RawTextConfigSchema = z
  .object({
    model_type: z.string().optional(),
    hidden_size: z.number().int().positive(),
    intermediate_size: z.number().int().positive(),
    num_hidden_layers: z.number().int().positive(),
    vocab_size: z.number().int().positive(),
    num_attention_heads: z.number().int().positive(),
    num_key_value_heads: z.number().int().positive().optional(),
    head_dim: z.number().int().positive().optional(),
    rms_norm_eps: z.number().positive().default(1e-6),
    max_position_embeddings: z.number().int().positive().default(4096),
    tie_word_embeddings: z.boolean().default(false),
    attn_output_gate: z.boolean().default(false),
    rope_theta: z.number().positive().optional(),
    partial_rotary_factor: z.number().gt(0).lte(1).optional(),
    rope_parameters: RopeParametersSchema.optional(),
    layer_types: z.array(z.string()).optional(),
    linear_conv_kernel_dim: z.number().int().positive().optional(),
    linear_key_head_dim: z.number().int().positive().optional(),
    linear_num_key_heads: z.number().int().positive().optional(),
    linear_num_value_heads: z.number().int().positive().optional(),
    linear_value_head_dim: z.number().int().positive().optional(),
    mtp_num_hidden_layers: z.number().int().nonnegative().optional(),
    mtp_use_dedicated_embeddings: z.boolean().optional(),
    eos_token_id: z.union([z.number().int(), z.array(z.number().int())]).optional(),
  })
  .passthrough();

export type RawTextConfig = z.infer<typeof RawTextConfigSchema>;

export const RawRootConfigSchema = z
  .object({
    architectures: z.array(z.string()).default([]),
    model_type: z.string().default('unknown'),
    text_config: RawTextConfigSchema.optional(),
    eos_token_id: z.union([z.number().int(), z.array(z.number().int())]).optional(),
  })
  .passthrough();

export interface InspectedCheckpoint {
  readonly checkpointDir: string;
  readonly directoryName: string;
  readonly tokenizerPath: string;
  readonly architectures: readonly string[];
  readonly rootModelType: string;
  readonly textConfig: RawTextConfig;
  readonly eosTokenIds: readonly number[];
  readonly tensorCount: number;
  readonly shardCount: number;
}

import { z } from 'zod';
import { CHAT_TEMPLATE_KINDS, TOOL_PROTOCOLS } from './chat-spec.dto';
import { EMBED_CODEC_IDS, LMHEAD_CODEC_IDS } from './quant-codec.dto';
import { TokenizerSpecSchema } from './tokenizer-spec.dto';
import { TuningSpecSchema } from './tuning.dto';

export const LAYER_TYPES = ['gated_deltanet', 'full_attention'] as const;
export type LayerType = (typeof LAYER_TYPES)[number];

export type { ChatTemplateKind } from './chat-spec.dto';
export { CHAT_TEMPLATE_KINDS };

export const AttentionSpecSchema = z.object({
  numQueryHeads: z.number().int().positive(),
  numKvHeads: z.number().int().positive(),
  headDim: z.number().int().positive(),
  outputGate: z.boolean().default(false),
  qkNorm: z.boolean().default(true),
  ropeDim: z.number().int().positive(),
  ropeTheta: z.number().positive(),
});
export type AttentionSpec = z.infer<typeof AttentionSpecSchema>;

export const DeltaNetSpecSchema = z.object({
  numKeyHeads: z.number().int().positive(),
  numValueHeads: z.number().int().positive(),
  headDim: z.number().int().positive(),
  convKernelDim: z.number().int().positive(),
});
export type DeltaNetSpec = z.infer<typeof DeltaNetSpecSchema>;

export const MtpSpecSchema = z.object({
  numLayers: z.number().int().nonnegative(),
  dedicatedEmbeddings: z.boolean().default(false),
});
export type MtpSpec = z.infer<typeof MtpSpecSchema>;

export const QuantizationSpecSchema = z.object({
  weightFormat: z
    .enum(['sb512_q4', 'superblock512_q4', 'q8', 'f16'])
    .default('sb512_q4')
    .transform((value) => (value === 'superblock512_q4' ? 'sb512_q4' : value)),
  lmHeadFormat: z.enum(LMHEAD_CODEC_IDS).default('exact_i8'),
  embedFormat: z.enum(EMBED_CODEC_IDS).default('f16'),
  superblockWeights: z.literal(512),
  superblockBytes: z.literal(272),
  mipsFineClusters: z.number().int().positive().default(2048),
});
export type QuantizationSpec = z.infer<typeof QuantizationSpecSchema>;

export const ModelSpecSchema = z.object({
  modelName: z.string().min(1),
  slug: z.string().regex(/^[a-z0-9][a-z0-9._-]*$/),
  family: z.enum(['qwen3_5_hybrid', 'standard_transformer']),
  numLayers: z.number().int().positive(),
  hiddenSize: z.number().int().positive(),
  intermediateSize: z.number().int().positive(),
  vocabSize: z.number().int().positive(),
  rmsNormEps: z.number().positive(),
  l2NormEps: z.number().positive().default(1e-6),
  maxPositionEmbeddings: z.number().int().positive(),
  tieWordEmbeddings: z.boolean().default(false),
  layerTypes: z.array(z.enum(LAYER_TYPES)).min(1),
  attention: AttentionSpecSchema,
  deltaNet: DeltaNetSpecSchema.nullable(),
  mtp: MtpSpecSchema,
  quantization: QuantizationSpecSchema,
  chatTemplate: z.enum(CHAT_TEMPLATE_KINDS),
  toolProtocol: z.enum(TOOL_PROTOCOLS).default('none'),
  tokenizer: TokenizerSpecSchema.default({
    kind: 'hf-bpe',
    normalizer: 'NFC',
    byteFallback: true,
  }),
  tuning: TuningSpecSchema.default({ options: {} }),
  eosTokenIds: z.array(z.number().int().nonnegative()).min(1),
});
export type ModelSpec = z.infer<typeof ModelSpecSchema>;

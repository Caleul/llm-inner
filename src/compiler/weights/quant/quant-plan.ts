import { ModelSpec } from '../../ir/model-spec.dto';
import { QUANT_CODEC_DEFINE, QUANT_CODEC_ENUM, QuantCodecId } from '../../ir/quant-codec.dto';

export interface QuantAssignment {
  readonly role: 'layer' | 'lmhead' | 'embed';
  readonly codec: QuantCodecId;
}

export interface QuantPlan {
  readonly weightCodec: QuantCodecId;
  readonly lmHeadCodec: QuantCodecId;
  readonly embedCodec: QuantCodecId;
  readonly assignments: readonly QuantAssignment[];
}

const LAYER_CODECS = new Set<QuantCodecId>(['sb512_q4']);
const METAL_LMHEAD = new Set<QuantCodecId>([
  'exact_i8',
  'qpack_q6',
  'qpack_q5',
  'qpack_q4',
  'qpack_q3',
  'qpack_q2',
]);
const METAL_EMBED = new Set<QuantCodecId>([
  'b8',
  'f16',
  'qpack_q6',
  'qpack_q5',
  'qpack_q4',
  'qpack_q3',
  'qpack_q2',
]);
const CUDA_LMHEAD = new Set<QuantCodecId>(['exact_i8']);
const CUDA_EMBED = new Set<QuantCodecId>(['b8', 'f16']);

export function buildQuantPlan(spec: ModelSpec): QuantPlan {
  return {
    weightCodec: spec.quantization.weightFormat,
    lmHeadCodec: spec.quantization.lmHeadFormat,
    embedCodec: spec.quantization.embedFormat,
    assignments: [
      { role: 'layer', codec: spec.quantization.weightFormat },
      { role: 'lmhead', codec: spec.quantization.lmHeadFormat },
      { role: 'embed', codec: spec.quantization.embedFormat },
    ],
  };
}

export function validateQuantPlan(plan: QuantPlan, backendId: string): void {
  if (!LAYER_CODECS.has(plan.weightCodec)) {
    throw new Error(
      `Unsupported QuantCodec "${plan.weightCodec}" for layer weights on ${backendId}: ` +
        'only sb512_q4 has a runtime kernel',
    );
  }
  const lmhead = backendId === 'cuda' ? CUDA_LMHEAD : METAL_LMHEAD;
  if (!lmhead.has(plan.lmHeadCodec)) {
    throw new Error(
      `Unsupported QuantCodec "${plan.lmHeadCodec}" for lm_head on ${backendId} ` +
        `(supported: ${[...lmhead].join(', ')})`,
    );
  }
  const embed = backendId === 'cuda' ? CUDA_EMBED : METAL_EMBED;
  if (!embed.has(plan.embedCodec)) {
    throw new Error(
      `Unsupported QuantCodec "${plan.embedCodec}" for embedding on ${backendId} ` +
        `(supported: ${[...embed].join(', ')})`,
    );
  }
}

export function quantHeaderDefines(plan: QuantPlan): string[] {
  const ids = Object.keys(QUANT_CODEC_ENUM) as QuantCodecId[];
  const enums = ids.map((id) => `#define ${QUANT_CODEC_DEFINE[id]} ${QUANT_CODEC_ENUM[id]}`);
  return [
    ...enums,
    `#define MODEL_WEIGHT_CODEC ${QUANT_CODEC_DEFINE[plan.weightCodec]}`,
    `#define MODEL_LMHEAD_CODEC ${QUANT_CODEC_DEFINE[plan.lmHeadCodec]}`,
    `#define MODEL_EMBED_CODEC ${QUANT_CODEC_DEFINE[plan.embedCodec]}`,
    `#define MODEL_WEIGHT_CODEC_ID ${QUANT_CODEC_ENUM[plan.weightCodec]}`,
    `#define MODEL_LMHEAD_CODEC_ID ${QUANT_CODEC_ENUM[plan.lmHeadCodec]}`,
    `#define MODEL_EMBED_CODEC_ID ${QUANT_CODEC_ENUM[plan.embedCodec]}`,
  ];
}

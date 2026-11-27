export const QUANT_CODEC_IDS = [
  'sb512_q4',
  'q8',
  'f16',
  'exact_i8',
  'b8',
  'qpack_q6',
  'qpack_q5',
  'qpack_q4',
  'qpack_q3',
  'qpack_q2',
] as const;
export type QuantCodecId = (typeof QUANT_CODEC_IDS)[number];

export const WEIGHT_CODEC_IDS = ['sb512_q4', 'q8', 'f16'] as const;
export const LMHEAD_CODEC_IDS = [
  'exact_i8',
  'qpack_q6',
  'qpack_q5',
  'qpack_q4',
  'qpack_q3',
  'qpack_q2',
  'q8',
  'f16',
] as const;
export const EMBED_CODEC_IDS = [
  'b8',
  'f16',
  'qpack_q6',
  'qpack_q5',
  'qpack_q4',
  'qpack_q3',
  'qpack_q2',
  'q8',
] as const;

/** Stable numeric ids shared by the generated C header and the runtime. */
export const QUANT_CODEC_ENUM: Record<QuantCodecId, number> = {
  sb512_q4: 1,
  q8: 2,
  f16: 3,
  exact_i8: 4,
  b8: 5,
  qpack_q6: 6,
  qpack_q5: 7,
  qpack_q4: 8,
  qpack_q3: 9,
  qpack_q2: 10,
};

export const QUANT_CODEC_DEFINE: Record<QuantCodecId, string> = {
  sb512_q4: 'MODEL_CODEC_SB512_Q4',
  q8: 'MODEL_CODEC_Q8',
  f16: 'MODEL_CODEC_F16',
  exact_i8: 'MODEL_CODEC_EXACT_I8',
  b8: 'MODEL_CODEC_B8',
  qpack_q6: 'MODEL_CODEC_QPACK_Q6',
  qpack_q5: 'MODEL_CODEC_QPACK_Q5',
  qpack_q4: 'MODEL_CODEC_QPACK_Q4',
  qpack_q3: 'MODEL_CODEC_QPACK_Q3',
  qpack_q2: 'MODEL_CODEC_QPACK_Q2',
};

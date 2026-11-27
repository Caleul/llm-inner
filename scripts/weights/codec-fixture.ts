import { ModelSpec, ModelSpecSchema } from '../../src/compiler/ir/model-spec.dto';
import { buildQuantPlan, validateQuantPlan } from '../../src/compiler/weights/quant/quant-plan';

export const ROWS = 64;
export const COLS = 512;

export function codecInput(): Float32Array {
  const values = new Float32Array(ROWS * COLS);
  let state = 0x12345678;
  for (let i = 0; i < values.length; i += 1) {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    values[i] = (state / 0x1_0000_0000) * 2 - 1;
    if (i % 37 === 0) {
      values[i] = (values[i] ?? 0) * 6;
    }
  }
  return values;
}

export function rmse(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) {
    const delta = (a[i] ?? 0) - (b[i] ?? 0);
    sum += delta * delta;
  }
  return Math.sqrt(sum / a.length);
}

export function maxAbs(a: Float32Array, b: Float32Array): number {
  let max = 0;
  for (let i = 0; i < a.length; i += 1) {
    max = Math.max(max, Math.abs((a[i] ?? 0) - (b[i] ?? 0)));
  }
  return max;
}

export function codecSpec(overrides: Record<string, string>): ModelSpec {
  return ModelSpecSchema.parse({
    modelName: 'codec-fixture',
    slug: 'codec-fixture',
    family: 'standard_transformer',
    numLayers: 1,
    hiddenSize: 512,
    intermediateSize: 512,
    vocabSize: 512,
    rmsNormEps: 1e-6,
    maxPositionEmbeddings: 128,
    layerTypes: ['full_attention'],
    attention: {
      numQueryHeads: 4,
      numKvHeads: 4,
      headDim: 128,
      outputGate: false,
      ropeDim: 128,
      ropeTheta: 10000,
    },
    deltaNet: null,
    mtp: { numLayers: 0, dedicatedEmbeddings: false },
    quantization: {
      weightFormat: overrides.weightFormat ?? 'sb512_q4',
      lmHeadFormat: overrides.lmHeadFormat ?? 'exact_i8',
      embedFormat: overrides.embedFormat ?? 'b8',
      superblockWeights: 512,
      superblockBytes: 272,
      mipsFineClusters: 16,
    },
    chatTemplate: 'raw',
    eosTokenIds: [1],
  });
}

export function rejection(overrides: Record<string, string>): string {
  try {
    validateQuantPlan(buildQuantPlan(codecSpec(overrides)), 'metal');
    return '';
  } catch (error) {
    return error instanceof Error ? error.message : String(error);
  }
}

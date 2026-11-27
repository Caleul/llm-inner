import { ModelSpec, ModelSpecSchema } from '../../src/compiler/ir/model-spec.dto';
import { TensorIndex } from '../../src/compiler/ir/tensor-index.dto';

export function llamaFixtureSpec(): ModelSpec {
  return ModelSpecSchema.parse({
    modelName: 'llama3-fixture',
    slug: 'llama3-fixture',
    family: 'standard_transformer',
    numLayers: 2,
    hiddenSize: 4096,
    intermediateSize: 14336,
    vocabSize: 128256,
    rmsNormEps: 1e-5,
    l2NormEps: 1e-6,
    maxPositionEmbeddings: 8192,
    tieWordEmbeddings: false,
    layerTypes: ['full_attention', 'full_attention'],
    attention: {
      numQueryHeads: 32,
      numKvHeads: 8,
      headDim: 128,
      outputGate: false,
      qkNorm: false,
      ropeDim: 128,
      ropeTheta: 500000,
    },
    deltaNet: null,
    mtp: { numLayers: 0, dedicatedEmbeddings: false },
    quantization: {
      weightFormat: 'sb512_q4',
      lmHeadFormat: 'exact_i8',
      embedFormat: 'b8',
      superblockWeights: 512,
      superblockBytes: 272,
      mipsFineClusters: 2048,
    },
    chatTemplate: 'llama3',
    eosTokenIds: [128001],
  });
}

export function fixtureIndex(planNames: readonly string[], omit: string | null): TensorIndex {
  return {
    checkpointDir: '/fixture',
    tensorCount: planNames.length,
    shardCount: 1,
    tensors: planNames
      .filter((name) => name !== omit)
      .map((name) => ({
        name,
        shard: 'fixture.safetensors',
        dtype: 'BF16',
        shape: [4],
        dataOffsets: [0, 8] as [number, number],
      })),
  };
}

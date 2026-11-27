import { ModelSpec } from '../ir/model-spec.dto';
import { LayerPlan, WeightPlan, WeightRole, WeightTensorPlan } from '../ir/weight-plan.dto';
import { llamaFixedPlans } from './weight-plan.llama.fixed';
import { LLAMA_GLOBAL_NAMES, llamaLayerTensor, pickLlamaTensor } from './weight-plan.llama.names';
import { llamaShapes } from './weight-plan.llama.shapes';

function layerPlan(layer: number, map: Map<WeightRole, number[]>, qkNorm: boolean): LayerPlan {
  const matrixRoles: WeightRole[] = [
    'attn.q',
    'attn.k',
    'attn.v',
    'attn.o',
    'mlp.gate',
    'mlp.up',
    'mlp.down',
  ];
  const matrices: WeightTensorPlan[] = matrixRoles.map((role) => ({
    role,
    tensorName: llamaLayerTensor(role, layer),
    shape: map.get(role) ?? [],
    encoding: 'sb512',
  }));
  return {
    layer,
    kind: 'attention',
    ops: [
      { op: 'rmsnorm', roles: ['inputNorm'] },
      { op: 'matmul', roles: ['attn.q', 'attn.k', 'attn.v'] },
      { op: 'rope', roles: [] },
      { op: 'attention', roles: ['attn.q', 'attn.k', 'attn.v'] },
      { op: 'matmul', roles: ['attn.o'] },
      { op: 'swiglu', roles: ['mlp.gate', 'mlp.up'] },
      { op: 'matmul', roles: ['mlp.down'] },
    ],
    fixed: llamaFixedPlans(layer, map, qkNorm),
    matrices,
  };
}

export function llamaWeightPlan(
  spec: ModelSpec,
  available: ReadonlySet<string> | null = null,
): WeightPlan {
  const h = spec.hiddenSize;
  const map = llamaShapes(spec);
  const qkNorm = spec.attention.qkNorm;
  return {
    spec,
    embed: {
      role: 'embed',
      tensorName: pickLlamaTensor(LLAMA_GLOBAL_NAMES.embed, available),
      shape: [spec.vocabSize, h],
      encoding: 'embed_b8',
    },
    finalNorm: {
      role: 'finalNorm',
      tensorName: pickLlamaTensor(LLAMA_GLOBAL_NAMES.finalNorm, available),
      shape: [h],
      encoding: 'f32',
    },
    lmHead: {
      role: 'lmHead',
      tensorName: pickLlamaTensor(LLAMA_GLOBAL_NAMES.lmHead, available),
      shape: [spec.vocabSize, h],
      encoding: 'lmhead_i8',
    },
    layers: Array.from({ length: spec.numLayers }, (_, layer) => layerPlan(layer, map, qkNorm)),
    mtp: null,
  };
}

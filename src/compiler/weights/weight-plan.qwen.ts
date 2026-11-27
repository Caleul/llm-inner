import { ModelSpec } from '../ir/model-spec.dto';
import { LayerPlan, WeightPlan } from '../ir/weight-plan.dto';
import { qwenMtpPlan } from './weight-plan.qwen.mtp';
import {
  QWEN_GLOBAL_NAMES,
  qwenLayerKind,
  qwenLayerTensor,
  resolveNamedTensor,
} from './weight-plan.qwen.names';
import {
  qwenFixedRoles,
  qwenLayerOps,
  qwenLayerShapes,
  qwenMatrixRoles,
} from './weight-plan.qwen.shapes';

export function qwenLayerPlan(spec: ModelSpec, layer: number): LayerPlan {
  const kind = qwenLayerKind(spec, layer);
  const shapes = qwenLayerShapes(spec, layer);
  const fixed = qwenFixedRoles(kind).map((role) => ({
    role,
    tensorName: qwenLayerTensor(role, layer),
    shape: shapes.get(role) ?? [],
    encoding: 'f32' as const,
    addOne: role.includes('Norm'),
  }));
  const matrices = qwenMatrixRoles(kind).map((role) => ({
    role,
    tensorName: qwenLayerTensor(role, layer),
    shape: shapes.get(role) ?? [],
    encoding: 'sb512' as const,
  }));
  return {
    layer,
    kind,
    ops: qwenLayerOps(kind).map((op) => ({ op, roles: qwenMatrixRoles(kind) })),
    fixed,
    matrices,
  };
}
export function qwenWeightPlan(
  spec: ModelSpec,
  available: ReadonlySet<string> | null = null,
): WeightPlan {
  const h = spec.hiddenSize;
  const finalName = resolveNamedTensor(QWEN_GLOBAL_NAMES.finalNorm, available);
  return {
    spec,
    embed: {
      role: 'embed',
      tensorName: resolveNamedTensor(QWEN_GLOBAL_NAMES.embed, available),
      shape: [spec.vocabSize, h],
      encoding: 'embed_b8',
    },
    finalNorm: {
      role: 'finalNorm',
      tensorName: finalName,
      shape: [h],
      encoding: 'f32',
      addOne: true,
    },
    lmHead: {
      role: 'lmHead',
      tensorName: resolveNamedTensor(QWEN_GLOBAL_NAMES.lmHead, available),
      shape: [spec.vocabSize, h],
      encoding: 'lmhead_i8',
    },
    layers: Array.from({ length: spec.numLayers }, (_, layer) => qwenLayerPlan(spec, layer)),
    mtp: qwenMtpPlan(spec),
  };
}

import { ModelSpec } from '../ir/model-spec.dto';
import { TensorIndex } from '../ir/tensor-index.dto';
import { LayerPlan, WeightPlan, WeightTensorPlan } from '../ir/weight-plan.dto';
import { llamaWeightPlan } from './weight-plan.llama';
import { qwenWeightPlan } from './weight-plan.qwen';

export function availableTensorNames(index: TensorIndex | null): Set<string> | null {
  return index ? new Set(index.tensors.map((tensor) => tensor.name)) : null;
}

export function buildWeightPlan(spec: ModelSpec, index: TensorIndex | null = null): WeightPlan {
  const available = availableTensorNames(index);
  return spec.family === 'qwen3_5_hybrid'
    ? qwenWeightPlan(spec, available)
    : llamaWeightPlan(spec, available);
}

export function planTensorEntries(plan: WeightPlan): WeightTensorPlan[] {
  const entries: WeightTensorPlan[] = [plan.embed, plan.finalNorm, plan.lmHead];
  for (const layer of plan.layers) {
    entries.push(...layer.fixed, ...layer.matrices);
  }
  if (plan.mtp) {
    entries.push(...plan.mtp.fixed, ...plan.mtp.matrices);
  }
  return entries;
}

export const planLayerTensorNames = (layer: LayerPlan): string[] =>
  [...layer.fixed, ...layer.matrices].map((entry) => entry.tensorName);

export const planMatrixNames = (layer: LayerPlan): string[] =>
  layer.matrices.map((entry) => entry.tensorName);

export const planFixedNames = (layer: LayerPlan): string[] =>
  layer.fixed.map((entry) => entry.tensorName);

export function planSummary(plan: WeightPlan): Record<string, unknown> {
  return {
    family: plan.spec.family,
    layers: plan.layers.length,
    global: [plan.embed, plan.finalNorm, plan.lmHead].map((entry) => ({
      role: entry.role,
      tensorName: entry.tensorName,
      shape: entry.shape,
    })),
    layerKinds: plan.layers.map((layer) => layer.kind),
    mtp: plan.mtp ? { fixed: plan.mtp.fixed.length, matrices: plan.mtp.matrices.length } : null,
  };
}

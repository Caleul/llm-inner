import { ModelSpec } from '../ir/model-spec.dto';
import { buildLayerLayoutFromPlan } from './layer-layout.from-plan';
import { LayerLayoutSpec } from './layer-layout.types';
import { buildWeightPlan } from './weight-plan.builder';

export function assertLayerBytes(spec: ModelSpec, layer: number, bytes: number): void {
  const expected = buildLayerLayout(spec, layer).bytes;
  if (bytes !== expected) {
    throw new Error(`layer_${layer} encoded ${bytes} bytes, LayerLayout expects ${expected}`);
  }
}

/** LayerLayout is derived from the WeightPlan, not from ad-hoc shape code. */
export function buildLayerLayout(spec: ModelSpec, layer: number): LayerLayoutSpec {
  return buildLayerLayoutFromPlan(buildWeightPlan(spec), layer);
}

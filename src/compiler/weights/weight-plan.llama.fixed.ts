import { WeightRole, WeightTensorPlan } from '../ir/weight-plan.dto';
import { llamaLayerTensor } from './weight-plan.llama.names';

export function llamaFixedPlans(
  layer: number,
  map: Map<WeightRole, number[]>,
  qkNorm: boolean,
): WeightTensorPlan[] {
  const plans: WeightTensorPlan[] = (['inputNorm', 'postNorm'] as const).map((role) => ({
    role,
    tensorName: llamaLayerTensor(role, layer),
    shape: map.get(role) ?? [],
    encoding: 'f32',
  }));
  for (const role of ['attn.qNorm', 'attn.kNorm'] as const) {
    if (qkNorm) {
      plans.push({
        role,
        tensorName: llamaLayerTensor(role, layer),
        shape: map.get(role) ?? [],
        encoding: 'f32',
      });
    } else {
      plans.push({
        role,
        tensorName: '',
        shape: map.get(role) ?? [],
        encoding: 'f32',
        synthetic: 'ones',
      });
    }
  }
  return plans;
}

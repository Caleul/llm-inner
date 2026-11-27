import { InspectedCheckpoint } from '../frontend/checkpoint-config.dto';
import { ModelSpec } from './model-spec.dto';
import { TensorIndex } from './tensor-index.dto';
import { WeightPlan } from './weight-plan.dto';

export abstract class ModelProfileContract {
  abstract readonly id: string;
  abstract readonly certified: boolean;

  abstract supports(checkpoint: InspectedCheckpoint): boolean;

  abstract buildSpec(checkpoint: InspectedCheckpoint, slugOverride?: string): ModelSpec;

  /** Formal role -> tensor plan consumed by the packer and LayerLayout. */
  abstract buildWeightPlan(spec: ModelSpec, index?: TensorIndex | null): WeightPlan;
}

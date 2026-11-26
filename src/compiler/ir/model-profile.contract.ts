import { InspectedCheckpoint } from '../frontend/checkpoint-config.dto';
import { ModelSpec } from './model-spec.dto';

export abstract class ModelProfileContract {
  abstract readonly id: string;
  abstract readonly certified: boolean;

  abstract supports(checkpoint: InspectedCheckpoint): boolean;

  abstract buildSpec(checkpoint: InspectedCheckpoint, slugOverride?: string): ModelSpec;
}

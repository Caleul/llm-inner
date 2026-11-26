import { Injectable } from '@nestjs/common';
import { InspectedCheckpoint } from '../frontend/checkpoint-config.dto';
import { ModelProfileContract } from '../ir/model-profile.contract';
import { Qwen35HybridProfile } from './qwen35-hybrid.profile';
import { StandardTransformerProfile } from './standard-transformer.profile';

export interface ProfileSummary {
  readonly id: string;
  readonly certified: boolean;
}

@Injectable()
export class ProfileRegistry {
  private readonly profiles: readonly ModelProfileContract[];

  constructor(qwen35Hybrid: Qwen35HybridProfile, standardTransformer: StandardTransformerProfile) {
    this.profiles = [qwen35Hybrid, standardTransformer];
  }

  resolve(checkpoint: InspectedCheckpoint): ModelProfileContract {
    const matched = this.profiles.find((profile) => profile.supports(checkpoint));
    if (!matched) {
      const modelType = checkpoint.textConfig.model_type ?? checkpoint.rootModelType;
      throw new Error(
        `No compiler profile supports model_type="${modelType}" (${checkpoint.architectures.join(', ')})`,
      );
    }
    return matched;
  }

  listProfiles(): readonly ProfileSummary[] {
    return this.profiles.map((profile) => ({ id: profile.id, certified: profile.certified }));
  }
}

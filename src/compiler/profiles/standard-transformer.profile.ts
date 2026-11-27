import { Injectable } from '@nestjs/common';
import { InspectedCheckpoint } from '../frontend/checkpoint-config.dto';
import { ModelProfileContract } from '../ir/model-profile.contract';
import { ChatTemplateKind, ModelSpec, ModelSpecSchema } from '../ir/model-spec.dto';
import { TensorIndex } from '../ir/tensor-index.dto';
import { WeightPlan } from '../ir/weight-plan.dto';
import { llamaWeightPlan } from '../weights/weight-plan.llama';
import { toProfileSlug } from './profile-slug';
import { standardTokenizerFor } from './standard-transformer.tokenizer';

@Injectable()
export class StandardTransformerProfile extends ModelProfileContract {
  readonly id = 'standard_transformer';
  readonly certified = false;

  private static readonly SUPPORTED_TYPES = new Set([
    'llama',
    'mistral',
    'qwen2',
    'qwen3',
    'gemma',
    'gemma2',
    'gemma3_text',
  ]);

  private static detectTemplate(modelType: string): ChatTemplateKind {
    if (modelType === 'llama') {
      return 'llama3';
    }
    if (modelType.startsWith('qwen')) {
      return 'chatml';
    }
    return 'raw';
  }

  supports(checkpoint: InspectedCheckpoint): boolean {
    const modelType = checkpoint.textConfig.model_type ?? checkpoint.rootModelType;
    return StandardTransformerProfile.SUPPORTED_TYPES.has(modelType);
  }
  buildWeightPlan(spec: ModelSpec, index?: TensorIndex | null): WeightPlan {
    return llamaWeightPlan(spec, index ? new Set(index.tensors.map((t) => t.name)) : null);
  }

  buildSpec(checkpoint: InspectedCheckpoint, slugOverride?: string): ModelSpec {
    const cfg = checkpoint.textConfig;
    const modelType = cfg.model_type ?? checkpoint.rootModelType;
    const headDim = cfg.head_dim ?? Math.floor(cfg.hidden_size / cfg.num_attention_heads);
    const partialFactor =
      cfg.rope_parameters?.partial_rotary_factor ?? cfg.partial_rotary_factor ?? 1.0;
    const ropeDim = Math.round(headDim * partialFactor);
    const ropeTheta = cfg.rope_parameters?.rope_theta ?? cfg.rope_theta ?? 500_000;
    const slug = slugOverride ?? toProfileSlug(checkpoint.directoryName);

    return ModelSpecSchema.parse({
      modelName: slug,
      slug,
      family: 'standard_transformer',
      numLayers: cfg.num_hidden_layers,
      hiddenSize: cfg.hidden_size,
      intermediateSize: cfg.intermediate_size,
      vocabSize: cfg.vocab_size,
      rmsNormEps: cfg.rms_norm_eps,
      l2NormEps: 1e-6,
      maxPositionEmbeddings: cfg.max_position_embeddings,
      tieWordEmbeddings: cfg.tie_word_embeddings,
      layerTypes: Array.from({ length: cfg.num_hidden_layers }, () => 'full_attention' as const),
      attention: {
        numQueryHeads: cfg.num_attention_heads,
        numKvHeads: cfg.num_key_value_heads ?? cfg.num_attention_heads,
        headDim,
        outputGate: cfg.attn_output_gate,
        qkNorm:
          modelType === 'qwen3' || modelType.startsWith('gemma2') || modelType === 'gemma3_text',
        ropeDim,
        ropeTheta,
      },
      deltaNet: null,
      mtp: { numLayers: 0, dedicatedEmbeddings: false },
      quantization: {
        weightFormat: 'sb512_q4',
        lmHeadFormat: 'exact_i8',
        superblockWeights: 512,
        superblockBytes: 272,
        mipsFineClusters: 2048,
      },
      chatTemplate: StandardTransformerProfile.detectTemplate(modelType),
      tokenizer: standardTokenizerFor(modelType),
      eosTokenIds: checkpoint.eosTokenIds,
    });
  }
}

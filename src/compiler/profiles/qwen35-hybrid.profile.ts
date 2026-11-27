import { Injectable } from '@nestjs/common';
import { InspectedCheckpoint } from '../frontend/checkpoint-config.dto';
import { ModelProfileContract } from '../ir/model-profile.contract';
import { LayerType, ModelSpec, ModelSpecSchema } from '../ir/model-spec.dto';
import { TensorIndex } from '../ir/tensor-index.dto';
import { WeightPlan } from '../ir/weight-plan.dto';
import { qwenWeightPlan } from '../weights/weight-plan.qwen';
import { toProfileSlug } from './profile-slug';
import { QWEN35_TOKENIZER, QWEN35_TOOL_PROTOCOL, QWEN35_TUNING } from './qwen35-hybrid.constants';
@Injectable()
export class Qwen35HybridProfile extends ModelProfileContract {
  readonly id = 'qwen3_5_hybrid';
  readonly certified = true;
  private static mapLayerTypes(
    rawTypes: readonly string[] | undefined,
    count: number,
  ): LayerType[] {
    if (!rawTypes || rawTypes.length === 0) {
      return Array.from({ length: count }, (_, idx) =>
        (idx + 1) % 4 === 0 ? 'full_attention' : 'gated_deltanet',
      );
    }
    return rawTypes.map((kind) =>
      kind === 'full_attention' ? 'full_attention' : 'gated_deltanet',
    );
  }
  supports(checkpoint: InspectedCheckpoint): boolean {
    const modelType = checkpoint.textConfig.model_type ?? checkpoint.rootModelType;
    if (modelType === 'qwen3_5' || modelType === 'qwen3_5_text') {
      return true;
    }
    return checkpoint.architectures.some((arch) => arch.startsWith('Qwen3_5'));
  }
  buildWeightPlan(spec: ModelSpec, index?: TensorIndex | null): WeightPlan {
    return qwenWeightPlan(spec, index ? new Set(index.tensors.map((t) => t.name)) : null);
  }
  buildSpec(checkpoint: InspectedCheckpoint, slugOverride?: string): ModelSpec {
    const cfg = checkpoint.textConfig;
    const headDim = cfg.head_dim ?? Math.floor(cfg.hidden_size / cfg.num_attention_heads);
    const partialFactor =
      cfg.rope_parameters?.partial_rotary_factor ?? cfg.partial_rotary_factor ?? 0.25;
    const ropeDim = Math.round(headDim * partialFactor);
    const ropeTheta = cfg.rope_parameters?.rope_theta ?? cfg.rope_theta ?? 10_000_000;
    const slug = slugOverride ?? toProfileSlug(checkpoint.directoryName);
    const layerTypes = Qwen35HybridProfile.mapLayerTypes(cfg.layer_types, cfg.num_hidden_layers);

    return ModelSpecSchema.parse({
      modelName: slug,
      slug,
      family: 'qwen3_5_hybrid',
      numLayers: cfg.num_hidden_layers,
      hiddenSize: cfg.hidden_size,
      intermediateSize: cfg.intermediate_size,
      vocabSize: cfg.vocab_size,
      rmsNormEps: cfg.rms_norm_eps,
      l2NormEps: 1e-6,
      maxPositionEmbeddings: cfg.max_position_embeddings,
      tieWordEmbeddings: cfg.tie_word_embeddings,
      layerTypes,
      attention: {
        numQueryHeads: cfg.num_attention_heads,
        numKvHeads: cfg.num_key_value_heads ?? cfg.num_attention_heads,
        headDim,
        outputGate: cfg.attn_output_gate,
        qkNorm: true,
        ropeDim,
        ropeTheta,
      },
      deltaNet: {
        numKeyHeads: cfg.linear_num_key_heads ?? 16,
        numValueHeads: cfg.linear_num_value_heads ?? 48,
        headDim: cfg.linear_key_head_dim ?? 128,
        convKernelDim: cfg.linear_conv_kernel_dim ?? 4,
      },
      mtp: {
        numLayers: cfg.mtp_num_hidden_layers ?? 0,
        dedicatedEmbeddings: cfg.mtp_use_dedicated_embeddings ?? false,
      },
      quantization: {
        weightFormat: 'sb512_q4',
        lmHeadFormat: 'exact_i8',
        embedFormat: 'b8',
        superblockWeights: 512,
        superblockBytes: 272,
        mipsFineClusters: 2048,
      },
      chatTemplate: 'chatml',
      toolProtocol: QWEN35_TOOL_PROTOCOL,
      tokenizer: QWEN35_TOKENIZER,
      tuning: QWEN35_TUNING,
      eosTokenIds: checkpoint.eosTokenIds,
    });
  }
}

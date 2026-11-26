import { ModelSpec } from '../ir/model-spec.dto';
import { TensorIndex } from '../ir/tensor-index.dto';

export interface QwenDeltaTensors {
  readonly conv: string;
  readonly aLog: string;
  readonly dtBias: string;
  readonly norm: string;
  readonly inA: string;
  readonly inB: string;
  readonly qkv: string;
  readonly z: string;
  readonly out: string;
}

export interface QwenAttentionTensors {
  readonly qNorm: string;
  readonly kNorm: string;
  readonly q: string;
  readonly k: string;
  readonly v: string;
  readonly o: string;
}

export interface QwenMlpTensors {
  readonly gate: string;
  readonly up: string;
  readonly down: string;
}

export interface QwenLayerBinding {
  readonly layer: number;
  readonly kind: 'deltanet' | 'attention';
  readonly inputNorm: string;
  readonly postNorm: string;
  readonly delta: QwenDeltaTensors | null;
  readonly attention: QwenAttentionTensors | null;
  readonly mlp: QwenMlpTensors;
}

export class QwenLayerBinder {
  static bind(index: TensorIndex, spec: ModelSpec, layer: number): QwenLayerBinding {
    const layerType = spec.layerTypes[layer];
    if (!layerType) {
      throw new Error(`Layer ${layer} is outside the model spec`);
    }
    const names = new Set(index.tensors.map((tensor) => tensor.name));
    const prefix = `model.language_model.layers.${layer}.`;
    const require = (name: string): string => {
      const full = `${prefix}${name}`;
      if (!names.has(full)) {
        throw new Error(`Missing tensor "${full}"`);
      }
      return full;
    };
    const mlp = {
      gate: require('mlp.gate_proj.weight'),
      up: require('mlp.up_proj.weight'),
      down: require('mlp.down_proj.weight'),
    };
    if (layerType === 'gated_deltanet') {
      return {
        layer,
        kind: 'deltanet',
        inputNorm: require('input_layernorm.weight'),
        postNorm: require('post_attention_layernorm.weight'),
        delta: {
          conv: require('linear_attn.conv1d.weight'),
          aLog: require('linear_attn.A_log'),
          dtBias: require('linear_attn.dt_bias'),
          norm: require('linear_attn.norm.weight'),
          inA: require('linear_attn.in_proj_a.weight'),
          inB: require('linear_attn.in_proj_b.weight'),
          qkv: require('linear_attn.in_proj_qkv.weight'),
          z: require('linear_attn.in_proj_z.weight'),
          out: require('linear_attn.out_proj.weight'),
        },
        attention: null,
        mlp,
      };
    }
    return {
      layer,
      kind: 'attention',
      inputNorm: require('input_layernorm.weight'),
      postNorm: require('post_attention_layernorm.weight'),
      delta: null,
      attention: {
        qNorm: require('self_attn.q_norm.weight'),
        kNorm: require('self_attn.k_norm.weight'),
        q: require('self_attn.q_proj.weight'),
        k: require('self_attn.k_proj.weight'),
        v: require('self_attn.v_proj.weight'),
        o: require('self_attn.o_proj.weight'),
      },
      mlp,
    };
  }
}

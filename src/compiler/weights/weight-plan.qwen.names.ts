import { ModelSpec } from '../ir/model-spec.dto';
import { LayerKind, WeightRole } from '../ir/weight-plan.dto';

const PREFIX = 'model.language_model.layers';

export interface PlanNames {
  readonly embed: readonly string[];
  readonly finalNorm: readonly string[];
  readonly lmHead: readonly string[];
}

export const QWEN_GLOBAL_NAMES: PlanNames = {
  embed: ['model.language_model.embed_tokens.weight', 'model.embed_tokens.weight'],
  finalNorm: ['model.language_model.norm.weight', 'model.norm.weight'],
  lmHead: [
    'lm_head.weight',
    'model.language_model.embed_tokens.weight',
    'model.embed_tokens.weight',
  ],
};

export const qwenLayerKind = (spec: ModelSpec, layer: number): LayerKind =>
  spec.layerTypes[layer] === 'full_attention' ? 'attention' : 'deltanet';

const LAYER_SUFFIX: Partial<Record<WeightRole, string>> = {
  inputNorm: 'input_layernorm.weight',
  postNorm: 'post_attention_layernorm.weight',
  'attn.qNorm': 'self_attn.q_norm.weight',
  'attn.kNorm': 'self_attn.k_norm.weight',
  'attn.q': 'self_attn.q_proj.weight',
  'attn.k': 'self_attn.k_proj.weight',
  'attn.v': 'self_attn.v_proj.weight',
  'attn.o': 'self_attn.o_proj.weight',
  'delta.conv': 'linear_attn.conv1d.weight',
  'delta.aLog': 'linear_attn.A_log',
  'delta.dtBias': 'linear_attn.dt_bias',
  'delta.norm': 'linear_attn.norm.weight',
  'delta.inA': 'linear_attn.in_proj_a.weight',
  'delta.inB': 'linear_attn.in_proj_b.weight',
  'delta.qkv': 'linear_attn.in_proj_qkv.weight',
  'delta.z': 'linear_attn.in_proj_z.weight',
  'delta.out': 'linear_attn.out_proj.weight',
  'mlp.gate': 'mlp.gate_proj.weight',
  'mlp.up': 'mlp.up_proj.weight',
  'mlp.down': 'mlp.down_proj.weight',
};

export function qwenLayerTensor(role: WeightRole, layer: number): string {
  const suffix = LAYER_SUFFIX[role];
  if (!suffix) {
    throw new Error(`Unsupported Qwen layer role "${role}"`);
  }
  return `${PREFIX}.${layer}.${suffix}`;
}

export function resolveNamedTensor(
  candidates: readonly string[],
  available: ReadonlySet<string> | null,
): string {
  if (available) {
    const found = candidates.find((name) => available.has(name));
    if (!found) {
      throw new Error(`Missing tensor (${candidates.join(', ')})`);
    }
    return found;
  }
  return candidates[0] ?? '';
}

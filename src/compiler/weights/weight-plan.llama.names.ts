import { WeightRole } from '../ir/weight-plan.dto';

const PREFIX = 'model.layers';

export const LLAMA_GLOBAL_NAMES = {
  embed: ['model.embed_tokens.weight'],
  finalNorm: ['model.norm.weight'],
  lmHead: ['lm_head.weight', 'model.embed_tokens.weight'],
};

const LAYER_SUFFIX: Partial<Record<WeightRole, string>> = {
  inputNorm: 'input_layernorm.weight',
  postNorm: 'post_attention_layernorm.weight',
  'attn.qNorm': 'self_attn.q_norm.weight',
  'attn.kNorm': 'self_attn.k_norm.weight',
  'attn.q': 'self_attn.q_proj.weight',
  'attn.k': 'self_attn.k_proj.weight',
  'attn.v': 'self_attn.v_proj.weight',
  'attn.o': 'self_attn.o_proj.weight',
  'mlp.gate': 'mlp.gate_proj.weight',
  'mlp.up': 'mlp.up_proj.weight',
  'mlp.down': 'mlp.down_proj.weight',
};

export function llamaLayerTensor(role: WeightRole, layer: number): string {
  const suffix = LAYER_SUFFIX[role];
  if (!suffix) {
    throw new Error(`Unsupported Llama layer role "${role}"`);
  }
  return `${PREFIX}.${layer}.${suffix}`;
}

export function pickLlamaTensor(
  names: readonly string[],
  available: ReadonlySet<string> | null,
): string {
  if (!available) {
    return names[0] ?? '';
  }
  const found = names.find((name) => available.has(name));
  if (!found) {
    throw new Error(`Missing tensor (${names.join(', ')})`);
  }
  return found;
}

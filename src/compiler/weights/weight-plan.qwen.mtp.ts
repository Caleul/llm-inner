import { ModelSpec } from '../ir/model-spec.dto';
import { MtpWeightPlan, WeightRole, WeightTensorPlan } from '../ir/weight-plan.dto';

function mtpEntry(
  role: WeightRole,
  name: string,
  shape: number[],
  addOne = false,
): WeightTensorPlan {
  return { role, tensorName: name, shape, encoding: addOne ? 'f32' : 'sb512', addOne };
}

export function qwenMtpPlan(spec: ModelSpec): MtpWeightPlan | null {
  if (spec.mtp.numLayers <= 0) {
    return null;
  }
  const h = spec.hiddenSize;
  const inter = spec.intermediateSize;
  const a = spec.attention;
  const os = a.numQueryHeads * a.headDim;
  const fixed = [
    mtpEntry('mtp.preNormEmb', 'mtp.pre_fc_norm_embedding.weight', [h], true),
    mtpEntry('mtp.preNormHid', 'mtp.pre_fc_norm_hidden.weight', [h], true),
    mtpEntry('mtp.inNorm', 'mtp.layers.0.input_layernorm.weight', [h], true),
    mtpEntry('mtp.postNorm', 'mtp.layers.0.post_attention_layernorm.weight', [h], true),
    mtpEntry('mtp.qNorm', 'mtp.layers.0.self_attn.q_norm.weight', [a.headDim], true),
    mtpEntry('mtp.kNorm', 'mtp.layers.0.self_attn.k_norm.weight', [a.headDim], true),
    mtpEntry('mtp.outNorm', 'mtp.norm.weight', [h], true),
  ];
  const matrices = [
    mtpEntry('mtp.fc', 'mtp.fc.weight', [h, h * 2]),
    mtpEntry('mtp.attn.q', 'mtp.layers.0.self_attn.q_proj.weight', [a.outputGate ? os * 2 : os, h]),
    mtpEntry('mtp.attn.k', 'mtp.layers.0.self_attn.k_proj.weight', [a.numKvHeads * a.headDim, h]),
    mtpEntry('mtp.attn.v', 'mtp.layers.0.self_attn.v_proj.weight', [a.numKvHeads * a.headDim, h]),
    mtpEntry('mtp.attn.o', 'mtp.layers.0.self_attn.o_proj.weight', [h, os]),
    mtpEntry('mtp.mlp.gate', 'mtp.layers.0.mlp.gate_proj.weight', [inter, h]),
    mtpEntry('mtp.mlp.up', 'mtp.layers.0.mlp.up_proj.weight', [inter, h]),
    mtpEntry('mtp.mlp.down', 'mtp.layers.0.mlp.down_proj.weight', [h, inter]),
  ];
  return { fixed, matrices };
}

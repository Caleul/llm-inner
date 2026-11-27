import { ModelSpec } from '../ir/model-spec.dto';
import { WeightRole } from '../ir/weight-plan.dto';

export function llamaShapes(spec: ModelSpec): Map<WeightRole, number[]> {
  const h = spec.hiddenSize;
  const inter = spec.intermediateSize;
  const a = spec.attention;
  const os = a.numQueryHeads * a.headDim;
  return new Map<WeightRole, number[]>([
    ['inputNorm', [h]],
    ['postNorm', [h]],
    ['attn.qNorm', [a.headDim]],
    ['attn.kNorm', [a.headDim]],
    ['attn.q', [os, h]],
    ['attn.k', [a.numKvHeads * a.headDim, h]],
    ['attn.v', [a.numKvHeads * a.headDim, h]],
    ['attn.o', [h, os]],
    ['mlp.gate', [inter, h]],
    ['mlp.up', [inter, h]],
    ['mlp.down', [h, inter]],
  ]);
}

import { ModelSpec } from '../ir/model-spec.dto';
import { WeightOp, WeightRole } from '../ir/weight-plan.dto';

export function qwenLayerShapes(spec: ModelSpec, layer: number): Map<WeightRole, number[]> {
  const h = spec.hiddenSize;
  const inter = spec.intermediateSize;
  const shapes = new Map<WeightRole, number[]>([
    ['inputNorm', [h]],
    ['postNorm', [h]],
    ['mlp.gate', [inter, h]],
    ['mlp.up', [inter, h]],
    ['mlp.down', [h, inter]],
  ]);
  if (spec.layerTypes[layer] !== 'full_attention') {
    const dn = spec.deltaNet;
    if (!dn) {
      throw new Error(`Layer ${layer} needs deltaNet spec`);
    }
    const qkv = dn.numKeyHeads * dn.headDim * 2 + dn.numValueHeads * dn.headDim;
    const vs = dn.numValueHeads * dn.headDim;
    shapes.set('delta.conv', [qkv, 1, dn.convKernelDim]);
    shapes.set('delta.aLog', [dn.numValueHeads]);
    shapes.set('delta.dtBias', [dn.numValueHeads]);
    shapes.set('delta.norm', [dn.headDim]);
    shapes.set('delta.inA', [dn.numValueHeads, h]);
    shapes.set('delta.inB', [dn.numValueHeads, h]);
    shapes.set('delta.qkv', [qkv, h]);
    shapes.set('delta.z', [vs, h]);
    shapes.set('delta.out', [h, vs]);
    return shapes;
  }
  const a = spec.attention;
  const os = a.numQueryHeads * a.headDim;
  shapes.set('attn.qNorm', [a.headDim]);
  shapes.set('attn.kNorm', [a.headDim]);
  shapes.set('attn.q', [a.outputGate ? os * 2 : os, h]);
  shapes.set('attn.k', [a.numKvHeads * a.headDim, h]);
  shapes.set('attn.v', [a.numKvHeads * a.headDim, h]);
  shapes.set('attn.o', [h, os]);
  return shapes;
}

export const qwenLayerOps = (kind: 'deltanet' | 'attention'): readonly WeightOp[] =>
  kind === 'deltanet'
    ? ['rmsnorm', 'matmul', 'deltanet', 'matmul', 'swiglu']
    : ['rmsnorm', 'matmul', 'rope', 'attention', 'matmul', 'swiglu'];

export const qwenFixedRoles = (kind: 'deltanet' | 'attention'): readonly WeightRole[] =>
  kind === 'deltanet'
    ? (['inputNorm', 'postNorm', 'delta.conv', 'delta.aLog', 'delta.dtBias', 'delta.norm'].concat([
        'delta.inA',
        'delta.inB',
      ]) as WeightRole[])
    : ['inputNorm', 'postNorm', 'attn.qNorm', 'attn.kNorm'];

export const qwenMatrixRoles = (kind: 'deltanet' | 'attention'): readonly WeightRole[] =>
  kind === 'deltanet'
    ? ['delta.qkv', 'delta.z', 'delta.out', 'mlp.gate', 'mlp.up', 'mlp.down']
    : ['attn.q', 'attn.k', 'attn.v', 'attn.o', 'mlp.gate', 'mlp.up', 'mlp.down'];

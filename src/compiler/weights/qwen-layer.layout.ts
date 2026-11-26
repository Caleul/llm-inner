import { QwenLayerBinding } from './qwen-layer.binder';

export interface FixedFloatTensor {
  readonly name: string;
  readonly addOne: boolean;
}

export function fixedFloatTensors(binding: QwenLayerBinding): FixedFloatTensor[] {
  if (binding.delta) {
    return [
      { name: binding.inputNorm, addOne: true },
      { name: binding.postNorm, addOne: true },
      { name: binding.delta.conv, addOne: false },
      { name: binding.delta.aLog, addOne: false },
      { name: binding.delta.dtBias, addOne: false },
      { name: binding.delta.norm, addOne: false },
      { name: binding.delta.inA, addOne: false },
      { name: binding.delta.inB, addOne: false },
    ];
  }
  const attention = binding.attention;
  if (!attention) {
    throw new Error('Layer has neither DeltaNet nor attention tensors');
  }
  return [
    { name: binding.inputNorm, addOne: true },
    { name: binding.postNorm, addOne: true },
    { name: attention.qNorm, addOne: true },
    { name: attention.kNorm, addOne: true },
  ];
}

export function matrixNames(binding: QwenLayerBinding): string[] {
  const base = [binding.mlp.gate, binding.mlp.up, binding.mlp.down];
  if (binding.delta) {
    return [binding.delta.qkv, binding.delta.z, binding.delta.out, ...base];
  }
  const attention = binding.attention;
  if (!attention) {
    throw new Error('Layer has neither DeltaNet nor attention tensors');
  }
  return [attention.q, attention.k, attention.v, attention.o, ...base];
}

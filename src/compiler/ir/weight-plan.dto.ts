import { ModelSpec } from './model-spec.dto';

/** Semantic roles the compiler, packer and runtime bind to concrete tensors. */
export const WEIGHT_ROLES = [
  'embed',
  'finalNorm',
  'lmHead',
  'inputNorm',
  'postNorm',
  'attn.qNorm',
  'attn.kNorm',
  'attn.q',
  'attn.k',
  'attn.v',
  'attn.o',
  'delta.conv',
  'delta.aLog',
  'delta.dtBias',
  'delta.norm',
  'delta.inA',
  'delta.inB',
  'delta.qkv',
  'delta.z',
  'delta.out',
  'mlp.gate',
  'mlp.up',
  'mlp.down',
  'mtp.preNormEmb',
  'mtp.preNormHid',
  'mtp.fc',
  'mtp.inNorm',
  'mtp.postNorm',
  'mtp.qNorm',
  'mtp.kNorm',
  'mtp.outNorm',
  'mtp.attn.q',
  'mtp.attn.k',
  'mtp.attn.v',
  'mtp.attn.o',
  'mtp.mlp.gate',
  'mtp.mlp.up',
  'mtp.mlp.down',
] as const;
export type WeightRole = (typeof WEIGHT_ROLES)[number];

export type WeightEncoding = 'f32' | 'sb512' | 'embed_b8' | 'lmhead_i8' | 'qpack';
export type WeightOp = 'rmsnorm' | 'matmul' | 'rope' | 'attention' | 'swiglu' | 'deltanet';
export type LayerKind = 'deltanet' | 'attention';

export interface WeightTensorPlan {
  readonly role: WeightRole;
  readonly tensorName: string;
  readonly shape: readonly number[];
  readonly encoding: WeightEncoding;
  /** Qwen layernorm weights are stored as 1 + w. */
  readonly addOne?: boolean;
  /** Runtime-synthesized tensor (no checkpoint source), e.g. Llama's absent Q/K norm. */
  readonly synthetic?: 'ones';
}

export interface LayerOpPlan {
  readonly op: WeightOp;
  readonly roles: readonly WeightRole[];
}

export interface LayerPlan {
  readonly layer: number;
  readonly kind: LayerKind;
  readonly ops: readonly LayerOpPlan[];
  readonly fixed: readonly WeightTensorPlan[];
  readonly matrices: readonly WeightTensorPlan[];
}

export interface MtpWeightPlan {
  readonly fixed: readonly WeightTensorPlan[];
  readonly matrices: readonly WeightTensorPlan[];
}

export interface WeightPlan {
  readonly spec: ModelSpec;
  readonly embed: WeightTensorPlan;
  readonly finalNorm: WeightTensorPlan;
  readonly lmHead: WeightTensorPlan;
  readonly layers: readonly LayerPlan[];
  readonly mtp: MtpWeightPlan | null;
}

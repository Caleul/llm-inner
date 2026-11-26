import { Injectable } from '@nestjs/common';
import { BackendDescriptor } from '../ir/backend.dto';
import { CrossLayerCollapseConfig } from '../ir/experiments.dto';
import { CollapsedLayerPairPlan, LoweringPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import { CompilerPassContract } from './compiler-pass.contract';

const STRATEGY_ID = { ridge_ls: 0, affine_taylor: 1, identity_residual: 2 } as const;

function validatePair(spec: ModelSpec, used: Set<number>, a: number, b: number): string | null {
  if (a < 0 || b < 0 || a >= spec.numLayers || b >= spec.numLayers || b !== a + 1) {
    return `collapse: skipped invalid pair [${a}, ${b}] (must be adjacent in-bounds)`;
  }
  if (a >= 64) {
    return `collapse: skipped pair [${a}, ${b}] (layer index >= 64 exceeds 64-bit mask)`;
  }
  const [kindA, kindB] = [spec.layerTypes[a], spec.layerTypes[b]];
  if (!kindA || kindA !== kindB) {
    return `collapse: skipped heterogeneous pair [${a}, ${b}] (${kindA} != ${kindB})`;
  }
  return used.has(a) || used.has(b) ? `collapse: skipped overlapping pair [${a}, ${b}]` : null;
}

export function selectCollapsePairs(spec: ModelSpec, cfg: CrossLayerCollapseConfig) {
  const pairs: CollapsedLayerPairPlan[] = [];
  const diagnostics: string[] = [];
  const used = new Set<number>();
  const add = (a: number, b: number, explicit: boolean): boolean => {
    const [err, kind] = [validatePair(spec, used, a, b), spec.layerTypes[a]];
    if (err || !kind) {
      if (explicit && err) {
        diagnostics.push(err);
      }
      return false;
    }
    used.add(a).add(b);
    pairs.push({
      firstLayer: a,
      secondLayer: b,
      kind,
      strategy: cfg.strategy,
      calibrationRegularization: cfg.regularization,
      estimatedDispatchReduction: kind === 'gated_deltanet' ? 6 : 5,
    });
    return true;
  };
  if (cfg.layerPairs.length > 0) {
    cfg.layerPairs.forEach(([a, b]) => {
      add(a, b, true);
    });
  } else {
    for (
      let l = Math.floor(spec.numLayers * cfg.startLayerRatio);
      l + 1 < spec.numLayers && l < 64 && pairs.length < cfg.maxCollapsedPairs;
      l += add(l, l + 1, false) ? 2 : 1
    ) {}
  }
  let [maskLo, maskHi] = [0, 0];
  for (const { firstLayer: f } of pairs) {
    maskLo = f < 32 ? (maskLo | (1 << f)) >>> 0 : maskLo;
    maskHi = f >= 32 ? (maskHi | (1 << (f - 32))) >>> 0 : maskHi;
  }
  return { pairs, diagnostics, maskLo, maskHi };
}

@Injectable()
export class CrossLayerCollapsePass extends CompilerPassContract {
  readonly name = 'cross_layer_collapse';
  apply(spec: ModelSpec, backend: BackendDescriptor, plan: LoweringPlan): LoweringPlan {
    const cfg = spec.tuning.experiments?.crossLayerCollapse;
    const on = Boolean(cfg?.enabled);
    const res =
      on && cfg
        ? selectCollapsePairs(spec, cfg)
        : { pairs: [], diagnostics: [], maskLo: 0, maskHi: 0 };
    const active = on && res.pairs.length > 0;
    const mb = ((spec.hiddenSize * spec.hiddenSize * 2) / 1e6).toFixed(1);
    const hw =
      backend.id === 'cuda'
        ? 'cuda: FP16 WMMA (B>=8) & fused GEMV (B<8); prefer low-rank U*V^T to bound HBM.'
        : `${backend.id}: FP16 dense (${mb} MB/pair) vs SB512 4-bit; fits 36GB unified RAM.`;
    const risk = `collapse: ${res.pairs.length} pair(s) [${cfg?.strategy ?? 'off'}], dense=${mb} MB/pair; gate err<=${cfg?.maxErrorThreshold ?? 0} (SwiGLU/state collapse risks PPL).`;
    return {
      ...plan,
      collapsedPairs: active ? res.pairs : plan.collapsedPairs,
      diagnostics: on ? [...plan.diagnostics, ...res.diagnostics, risk, hw] : plan.diagnostics,
      defines: {
        ...plan.defines,
        ENABLE_CROSS_LAYER_COLLAPSE: active ? 1 : 0,
        COLLAPSE_NUM_PAIRS: res.pairs.length,
        COLLAPSE_STRATEGY_ID: active && cfg ? STRATEGY_ID[cfg.strategy] : 0,
        ...(active && cfg ? { COLLAPSE_REG_EPS: cfg.regularization } : {}),
        COLLAPSE_PAIR_MASK_LO: res.maskLo,
        COLLAPSE_PAIR_MASK_HI: res.maskHi,
      },
    };
  }
}

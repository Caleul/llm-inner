import { Injectable } from '@nestjs/common';
import { BackendDescriptor } from '../ir/backend.dto';
import { LoweringPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';
import { CompilerPassContract } from './compiler-pass.contract';
import {
  buildHorizontalSuperMatrices,
  buildSpeculativeTree,
  estimateWideTreeRoofline,
} from './wide-tree-supermatrix.planner';

const OFF = {
  ENABLE_WIDE_TREE_SUPERMATRIX: 0,
  MAX_VERIFY_B: 8,
  ENABLE_HORIZONTAL_FUSION: 0,
  WIDE_TREE_EXACT_ARITH: 1,
  SUPERMATRIX_GROUPS: 0,
} as const;

export function estimateTreeVramDeltaBytes(
  spec: ModelSpec,
  maxVerifyBatch: number,
  backendId = 'cuda',
): number {
  const extra = Math.max(0, maxVerifyBatch - 1);
  const full = spec.layerTypes.filter((k) => k === 'full_attention').length;
  const dnN = spec.layerTypes.length - full;
  const kv = full * 4 * spec.attention.numKvHeads * spec.attention.headDim * extra;
  const act = (spec.hiddenSize * 8 + spec.intermediateSize * 3) * 4 * extra;
  const dn = spec.deltaNet;
  if (!dn || dnN === 0) {
    return kv + act;
  }
  const perTok =
    backendId === 'metal'
      ? (dn.numKeyHeads * dn.headDim + dn.numValueHeads * dn.headDim + 2 * dn.numValueHeads) * 4
      : dn.numValueHeads * dn.headDim ** 2 * 4;
  return kv + act + dnN * perTok * extra;
}

@Injectable()
export class WideTreeSupermatrixPass extends CompilerPassContract {
  readonly name = 'wide_tree_supermatrix';

  apply(spec: ModelSpec, be: BackendDescriptor, plan: LoweringPlan): LoweringPlan {
    const cfg = spec.tuning.experiments?.wideTreeSupermatrix;
    if (!cfg?.enabled) {
      return { ...plan, defines: { ...plan.defines, ...OFF } };
    }
    const maxB = be.id === 'metal' ? Math.min(cfg.maxVerifyBatch, 8) : cfg.maxVerifyBatch;
    const tree = buildSpeculativeTree(maxB, cfg.treeWidth, cfg.treeDepth);
    const superMatrices = cfg.horizontalFusion ? buildHorizontalSuperMatrices(spec) : [];
    const full = spec.layerTypes.filter((k) => k === 'full_attention').length;
    const saved = superMatrices.reduce((acc, g) => {
      const n =
        g.groupName === 'mlp_gate_up'
          ? spec.layerTypes.length
          : g.layerKind === 'full_attention'
            ? full
            : spec.layerTypes.length - full;
      return acc + g.dispatchSavingsPerLayer * n;
    }, 0);
    const pt = estimateWideTreeRoofline(spec, [maxB])[0];
    const mb = (estimateTreeVramDeltaBytes(spec, maxB, be.id) / 1048576).toFixed(1);
    const ai = pt ? pt.arithmeticIntensity.toFixed(1) : '0.0';
    const [a100, h100] = pt
      ? [(pt.a100ComputeUtil * 100).toFixed(1), (pt.h100ComputeUtil * 100).toFixed(1)]
      : ['0.0', '0.0'];
    const diagnostics = [
      ...plan.diagnostics,
      `wide_tree_supermatrix[${be.id}]: tree=${tree.numNodes}/${maxB} (w=${cfg.treeWidth},d=${cfg.treeDepth}), groups=${superMatrices.length} (-${saved} launches/step), AI=${ai} FLOP/B (A100 ${a100}%, H100 ${h100}%), mem=+${mb}MiB`,
    ];
    if (maxB < cfg.maxVerifyBatch) {
      diagnostics.push(
        `wide_tree_supermatrix[metal]: clamped maxVerifyBatch ${cfg.maxVerifyBatch} -> ${maxB}`,
      );
    }
    return {
      ...plan,
      superMatrices,
      maxVerifyBatch: maxB,
      treeWidth: cfg.treeWidth,
      treeDepth: cfg.treeDepth,
      horizontalFusionEnabled: cfg.horizontalFusion,
      exactArithmetic: cfg.exactArithmetic,
      diagnostics,
      defines: {
        ...plan.defines,
        ENABLE_WIDE_TREE_SUPERMATRIX: 1,
        MAX_VERIFY_B: maxB,
        TREE_WIDTH: cfg.treeWidth,
        TREE_DEPTH: cfg.treeDepth,
        ENABLE_HORIZONTAL_FUSION: cfg.horizontalFusion ? 1 : 0,
        WIDE_TREE_EXACT_ARITH: cfg.exactArithmetic ? 1 : 0,
        SUPERMATRIX_GROUPS: superMatrices.length,
      },
    };
  }
}

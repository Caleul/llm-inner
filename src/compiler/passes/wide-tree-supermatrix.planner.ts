import { HorizontalSuperMatrixPlan } from '../ir/lowering-plan.dto';
import { ModelSpec } from '../ir/model-spec.dto';

export interface SpeculativeTreeTopology {
  numNodes: number;
  parent: number[];
  depth: number[];
  ancMaskLo: number[];
  ancMaskHi: number[];
}

export interface RooflinePoint {
  batchSize: number;
  flopsPerWeight: number;
  arithmeticIntensity: number;
  a100ComputeUtil: number;
  h100ComputeUtil: number;
  memoryBoundA100: boolean;
  memoryBoundH100: boolean;
}

const A100_RIDGE = 312 / 2.0;
const H100_RIDGE = 989 / 3.35;

export function buildHorizontalSuperMatrices(spec: ModelSpec): HorizontalSuperMatrixPlan[] {
  const groups: HorizontalSuperMatrixPlan[] = [];
  const hasAttn = spec.layerTypes.includes('full_attention');
  const [a, dn, inCols] = [spec.attention, spec.deltaNet, spec.hiddenSize];
  if (hasAttn) {
    const qRows = a.numQueryHeads * a.headDim * (a.outputGate ? 2 : 1);
    groups.push({
      groupName: 'attn_qkv',
      layerKind: 'full_attention',
      fusedProjections: ['q_proj', 'k_proj', 'v_proj'],
      totalOutRows: qRows + 2 * a.numKvHeads * a.headDim,
      inCols,
      dispatchSavingsPerLayer: 2,
    });
  }
  if (dn !== null && spec.layerTypes.includes('gated_deltanet')) {
    groups.push({
      groupName: 'deltanet_qkvz',
      layerKind: 'gated_deltanet',
      fusedProjections: ['in_proj_qkv', 'in_proj_z'],
      totalOutRows: (dn.numKeyHeads + dn.numValueHeads) * dn.headDim * 2,
      inCols,
      dispatchSavingsPerLayer: 1,
    });
  }
  groups.push({
    groupName: 'mlp_gate_up',
    layerKind: hasAttn ? 'full_attention' : 'gated_deltanet',
    fusedProjections: ['gate_proj', 'up_proj'],
    totalOutRows: 2 * spec.intermediateSize,
    inCols,
    dispatchSavingsPerLayer: 1,
  });
  return groups;
}

export function buildSpeculativeTree(maxB: number, w: number, d: number): SpeculativeTreeTopology {
  if (!Number.isInteger(maxB) || maxB < 1 || maxB > 64) {
    throw new RangeError(`maxVerifyBatch must be in [1, 64], got ${maxB}`);
  }
  const parent = [-1];
  const depth = [0];
  const masks = [1n];
  for (let p = 0; p < parent.length && parent.length < maxB; p++) {
    const nextD = (depth[p] ?? 0) + 1;
    const pm = masks[p] ?? 1n;
    if (nextD < d) {
      for (let c = 0; c < w && parent.length < maxB; c++) {
        masks.push(pm | (1n << BigInt(parent.length)));
        parent.push(p);
        depth.push(nextD);
      }
    }
  }
  const ancMaskLo = masks.map((m) => Number(m & 0xffffffffn) >>> 0);
  const ancMaskHi = masks.map((m) => Number((m >> 32n) & 0xffffffffn) >>> 0);
  return { numNodes: parent.length, parent, depth, ancMaskLo, ancMaskHi };
}

export function estimateWideTreeRoofline(spec: ModelSpec, bs = [1, 4, 8, 16, 32]): RooflinePoint[] {
  const bpw = spec.quantization.superblockBytes / spec.quantization.superblockWeights;
  return bs.map((batchSize) => {
    const ai = (2 * batchSize) / bpw;
    return {
      batchSize,
      flopsPerWeight: 2 * batchSize,
      arithmeticIntensity: ai,
      a100ComputeUtil: Math.min(1, ai / A100_RIDGE),
      h100ComputeUtil: Math.min(1, ai / H100_RIDGE),
      memoryBoundA100: ai < A100_RIDGE,
      memoryBoundH100: ai < H100_RIDGE,
    };
  });
}

import { BackendDescriptor } from '../ir/backend.dto';
import { PwlActivationMode, VerticalSramMegablockConfig } from '../ir/experiments.dto';
import { ModelSpec } from '../ir/model-spec.dto';

export const PWL_MODE_CODES: Readonly<Record<PwlActivationMode, number>> = {
  exact_silu: 0,
  pwl_3seg: 1,
  pwl_5seg: 2,
  hard_swish: 3,
  relu_approx: 4,
};

type Seg = readonly [number, number, number];
const PWL3: readonly Seg[] = [
  [-1.1, -0.082321, -0.452767],
  [0.6, 0.399475, 0.077209],
  [3.75, 1.089875, -0.337031],
];
const PWL5: readonly Seg[] = [
  [-2.1, -0.067383, -0.370608],
  [-0.9, -0.059202, -0.353427],
  [0.25, 0.348426, 0.013438],
  [1.5, 0.900654, -0.124619],
  [4.5, 1.091213, -0.410457],
];

export const exactSilu = (x: number): number => x / (1 + Math.exp(-x));
const evalSegs = (x: number, segs: readonly Seg[]): number => {
  const hit = x <= -5.5 ? null : segs.find(([k]) => x <= k);
  return x <= -5.5 ? 0 : hit ? hit[1] * x + hit[2] : x;
};

const PWL_EVAL: Readonly<Record<PwlActivationMode, (x: number) => number>> = {
  exact_silu: exactSilu,
  pwl_3seg: (x) => evalSegs(x, PWL3),
  pwl_5seg: (x) => evalSegs(x, PWL5),
  hard_swish: (x) => (x <= -3 ? 0 : x >= 3 ? x : (x * (x + 3)) / 6),
  relu_approx: (x) => Math.max(0, x),
};

export const evaluatePwlSilu = (x: number, mode: PwlActivationMode): number => PWL_EVAL[mode](x);

export function measurePwlMaxError(mode: PwlActivationMode, range = 6, steps = 2400) {
  let maxAbsError = 0;
  let maxRelError = 0;
  let sumSq = 0;
  for (let i = 0; i <= steps; i += 1) {
    const x = -range + (2 * range * i) / steps;
    const ref = exactSilu(x);
    const err = Math.abs(ref - PWL_EVAL[mode](x));
    maxAbsError = Math.max(maxAbsError, err);
    maxRelError = Math.abs(ref) >= 0.1 ? Math.max(maxRelError, err / Math.abs(ref)) : maxRelError;
    sumSq += err * err;
  }
  const rmse = Math.sqrt(sumSq / (steps + 1));
  return { mode, maxAbsError, maxRelError, rmse };
}

export function resolveEffectiveSramKb(backend: BackendDescriptor, requestedKb: number): number {
  const hwCapKb = backend.id === 'cuda' ? (backend.target.includes('sm_90') ? 228 : 164) : 32;
  return Math.min(requestedKb, hwCapKb);
}

export function estimateMegablockSram(
  spec: ModelSpec,
  backend: BackendDescriptor,
  cfg: VerticalSramMegablockConfig,
  batchB: number,
  depth: number,
) {
  const effectiveSramKb = resolveEffectiveSramKb(backend, cfg.sramBudgetKb);
  const actTile = Math.min(512, spec.intermediateSize);
  const perTokBytes = (spec.hiddenSize + actTile) * 2;
  const sHBytes = batchB * spec.hiddenSize * 2;
  const sWBytes = cfg.useTensorCores ? 4096 : 2048;
  const sActBytes = batchB * actTile * 2;
  const scratchBytes = 512 + Math.max(0, depth - 1) * 128;
  const totalBytes = sHBytes + sWBytes + sActBytes + scratchBytes;
  const availBytes = Math.max(0, effectiveSramKb * 1024 - sWBytes - scratchBytes);
  const maxFitBatchB = perTokBytes > 0 ? Math.floor(availBytes / perTokBytes) : 0;
  const wCnt = 3 * spec.hiddenSize * spec.intermediateSize + 4 * spec.hiddenSize * spec.hiddenSize;
  const q = spec.quantization;
  const weightMbPerLayer = (wCnt * (q.superblockBytes / q.superblockWeights)) / (1024 * 1024);
  return {
    sHBytes,
    sWBytes,
    sActBytes,
    scratchBytes,
    totalBytes,
    effectiveSramKb,
    maxFitBatchB,
    fitsInSram: totalBytes <= effectiveSramKb * 1024,
    weightMbPerLayer,
  };
}

export type PwlErrorMetrics = ReturnType<typeof measurePwlMaxError>;
export type SramFootprintEstimate = ReturnType<typeof estimateMegablockSram>;

import { floatToHalf, halfToFloat } from '../half-float';

const MAX_SAMPLE = 65_536;
const ITERS = 16;

export function sampleStride(total: number): number {
  return Math.max(1, Math.floor(total / MAX_SAMPLE));
}

/** Deterministic Lloyd-Max fit with quantile init; centers are f16-rounded and sorted. */
export function fitQpackCodebook(levels: number, samples: Float32Array): Float32Array {
  const count = Math.min(samples.length, MAX_SAMPLE);
  if (count === 0) {
    throw new Error('qpack codebook needs samples');
  }
  const sorted = Float32Array.from(samples.subarray(0, count)).sort();
  const centers = new Float32Array(levels);
  for (let i = 0; i < levels; i += 1) {
    const q = Math.min(count - 1, Math.floor(((i + 0.5) * count) / levels));
    centers[i] = sorted[q] ?? 0;
  }
  const sums = new Float64Array(levels);
  const counts = new Uint32Array(levels);
  for (let iter = 0; iter < ITERS; iter += 1) {
    sums.fill(0);
    counts.fill(0);
    for (let i = 0; i < count; i += 1) {
      const value = samples[i] ?? 0;
      let best = 0;
      let bestDist = Math.abs(value - (centers[0] ?? 0));
      for (let c = 1; c < levels; c += 1) {
        const dist = Math.abs(value - (centers[c] ?? 0));
        if (dist < bestDist) {
          bestDist = dist;
          best = c;
        }
      }
      sums[best] = (sums[best] ?? 0) + value;
      counts[best] = (counts[best] ?? 0) + 1;
    }
    for (let c = 0; c < levels; c += 1) {
      if ((counts[c] ?? 0) > 0) {
        centers[c] = (sums[c] ?? 0) / (counts[c] ?? 1);
      }
    }
  }
  for (let c = 0; c < levels; c += 1) {
    centers[c] = halfToFloat(floatToHalf(centers[c] ?? 0));
  }
  return centers.sort();
}

export function quantizeToCodebook(value: number, centers: Float32Array): number {
  let lo = 0;
  let hi = centers.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if ((centers[mid] ?? 0) < value) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const best = lo;
  if (best > 0) {
    const prev = best - 1;
    if (Math.abs(value - (centers[prev] ?? 0)) <= Math.abs(value - (centers[best] ?? 0))) {
      return prev;
    }
  }
  return best;
}

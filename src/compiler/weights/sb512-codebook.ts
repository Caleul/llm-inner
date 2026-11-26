import { floatToHalf, halfToFloat } from './half-float';

const INIT_CENTERS = [
  -0.96, -0.78, -0.63, -0.5, -0.38, -0.27, -0.16, -0.05, 0.05, 0.16, 0.27, 0.38, 0.5, 0.63, 0.78,
  0.96,
] as const;

const MAX_SAMPLE_GROUPS = 384;
const KMEANS_ITERS = 12;

export function fitSb512Codebook(rows: number, cols: number, values: Float32Array): Float32Array {
  const nGrp = cols / 64;
  const totalGroups = rows * nGrp;
  const stride = Math.max(1, Math.floor(totalGroups / MAX_SAMPLE_GROUPS));
  const sampledGroups = Math.min(MAX_SAMPLE_GROUPS, Math.ceil(totalGroups / stride));
  const samples = new Float32Array(sampledGroups * 64);
  let out = 0;

  for (let g = 0; g < totalGroups && out < samples.length; g += stride) {
    const base = g * 64;
    let maxAbs = 0;
    for (let k = 0; k < 64; k += 1) {
      const a = Math.abs(values[base + k] ?? 0);
      if (a > maxAbs) {
        maxAbs = a;
      }
    }
    const scale = halfToFloat(floatToHalf(maxAbs));
    const inv = scale === 0 ? 0 : 1 / scale;
    for (let k = 0; k < 64; k += 1) {
      samples[out] = (values[base + k] ?? 0) * inv;
      out += 1;
    }
  }

  const centers = Float32Array.from(INIT_CENTERS);
  const sums = new Float64Array(16);
  const counts = new Uint32Array(16);

  for (let iter = 0; iter < KMEANS_ITERS; iter += 1) {
    sums.fill(0);
    counts.fill(0);
    for (let i = 0; i < out; i += 1) {
      const v = samples[i] ?? 0;
      let best = 0;
      let bestDist = Math.abs(v - (centers[0] ?? 0));
      for (let c = 1; c < 16; c += 1) {
        const d = Math.abs(v - (centers[c] ?? 0));
        if (d < bestDist) {
          bestDist = d;
          best = c;
        }
      }
      sums[best] = (sums[best] ?? 0) + v;
      counts[best] = (counts[best] ?? 0) + 1;
    }
    for (let c = 0; c < 16; c += 1) {
      const cnt = counts[c] ?? 0;
      if (cnt > 0) {
        centers[c] = (sums[c] ?? 0) / cnt;
      }
    }
    centers.sort();
  }

  for (let c = 0; c < 16; c += 1) {
    centers[c] = halfToFloat(floatToHalf(centers[c] ?? 0));
  }
  return centers;
}

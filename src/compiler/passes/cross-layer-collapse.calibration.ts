type Mat = readonly (readonly number[])[];
export interface LinearMapFit {
  weights: number[][];
  bias: number[];
}
export interface CollapseErrorMetrics {
  relFrobeniusError: number;
  meanCosineSimilarity: number;
  passedGate: boolean;
}
const dot = (a: readonly number[], b: readonly number[]) =>
  a.reduce((s, v, i) => s + v * (b[i] ?? 0), 0);

function solveAugmented(aug: Float64Array, n: number, w: number): void {
  for (let c = 0; c < n; c++) {
    let piv = c;
    for (let r = c + 1; r < n; r++) {
      if (Math.abs(aug[r * w + c] ?? 0) > Math.abs(aug[piv * w + c] ?? 0)) {
        piv = r;
      }
    }
    for (let k = c; piv !== c && k < w; k++) {
      [aug[c * w + k], aug[piv * w + k]] = [aug[piv * w + k] ?? 0, aug[c * w + k] ?? 0];
    }
    const d = aug[c * w + c] ?? 0;
    for (let k = c; Math.abs(d) > 1e-12 && k < w; k++) {
      aug[c * w + k] = (aug[c * w + k] ?? 0) / d;
    }
    for (let r = 0; r < n; r++) {
      const f = r === c ? 0 : (aug[r * w + c] ?? 0);
      for (let k = c; f !== 0 && k < w; k++) {
        aug[r * w + k] = (aug[r * w + k] ?? 0) - f * (aug[c * w + k] ?? 0);
      }
    }
  }
}

export function fitRidgeLinearMap(xs: Mat, ys: Mat, lambda: number): LinearMapFit {
  const [d, m] = [xs[0]?.length ?? 0, ys[0]?.length ?? 0];
  const [p, w] = [d + 1, d + 1 + m];
  const aug = new Float64Array(p * w);
  for (let r = 0; r < p; r++) {
    aug[r * w + r] = r < d ? lambda : 1e-12;
  }
  xs.forEach((x, i) => {
    const y = ys[i] ?? [];
    for (let r = 0; r < p; r++) {
      const xr = r < d ? (x[r] ?? 0) : 1;
      for (let c = 0; c < w; c++) {
        const xc = c < d ? (x[c] ?? 0) : c === d ? 1 : (y[c - p] ?? 0);
        aug[r * w + c] = (aug[r * w + c] ?? 0) + xr * xc;
      }
    }
  });
  solveAugmented(aug, p, w);
  const weights = Array.from({ length: m }, (_, j) =>
    Array.from({ length: d }, (_, c) => aug[c * w + p + j] ?? 0),
  );
  return { weights, bias: Array.from({ length: m }, (_, j) => aug[d * w + p + j] ?? 0) };
}

export function fitAffineTaylorMap(xs: Mat, ys: Mat, lambda: number): LinearMapFit {
  const avg = (mat: Mat) =>
    (mat[0] ?? []).map(
      (_, c) => mat.reduce((s, r) => s + (r[c] ?? 0), 0) / Math.max(mat.length, 1),
    );
  const [mx, my] = [avg(xs), avg(ys)];
  const { weights } = fitRidgeLinearMap(
    xs.map((r) => mx.map((v, c) => (r[c] ?? 0) - v)),
    ys.map((r) => my.map((v, j) => (r[j] ?? 0) - v)),
    lambda,
  );
  return { weights, bias: my.map((v, j) => v - dot(weights[j] ?? [], mx)) };
}

export function evaluateLinearCollapseError(
  xs: Mat,
  ys: Mat,
  fit: LinearMapFit,
  maxErr: number,
): CollapseErrorMetrics {
  let [errSq, refSq, cosSum] = [0, 0, 0];
  xs.forEach((x, i) => {
    const y = ys[i] ?? [];
    let [dp, ny, np] = [0, 0, 0];
    fit.weights.forEach((row, j) => {
      const p = (fit.bias[j] ?? 0) + dot(row, x);
      const t = y[j] ?? 0;
      [errSq, dp, ny, np] = [errSq + (t - p) ** 2, dp + t * p, ny + t * t, np + p * p];
    });
    refSq += ny;
    cosSum += ny > 1e-12 && np > 1e-12 ? dp / Math.sqrt(ny * np) : 1;
  });
  const relFrobeniusError = Math.sqrt(errSq) / Math.max(Math.sqrt(refSq), 1e-12);
  const meanCosineSimilarity = xs.length > 0 ? cosSum / xs.length : 1;
  return { relFrobeniusError, meanCosineSimilarity, passedGate: relFrobeniusError <= maxErr };
}

#!/usr/bin/env python3
"""F3-T05/F3-T07: GPTQ/AWQ/2-bit/Hadamard/PQ lm_head experiments.

Inputs are produced by the native harness:
  --hidden  hidden states (final RMSNorm output) for a teacher-forced sequence
  --logits  INT8 reference logits for the same sequence
  --lm8     lm_head_exact_i8.bin extracted from the artifact bundle
  --checkpoint  safetensors checkpoint for the BF16 lm_head
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", required=True)
    p.add_argument("--logits", required=True)
    p.add_argument("--lm8", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--final-norm", default="")
    p.add_argument("--rms-eps", type=float, default=1e-6)
    p.add_argument("--out", required=True)
    p.add_argument("--gptq", action="store_true")
    p.add_argument("--gptq-columns", type=int, default=1024)
    p.add_argument("--awq", action="store_true")
    p.add_argument("--two-bit", action="store_true")
    p.add_argument("--hadamard", action="store_true")
    p.add_argument("--pq", action="store_true")
    p.add_argument("--pq2", action="store_true")
    p.add_argument("--lowrank", action="store_true")
    p.add_argument("--save-gptq-q3", default="")
    return p.parse_args()


def read_u32_header(path, count):
    raw = np.fromfile(path, dtype=np.uint32, count=count)
    return raw


def read_hidden(path):
    hdr = read_u32_header(path, 2)
    n, h = int(hdr[0]), int(hdr[1])
    values = np.fromfile(path, dtype=np.float32, offset=8).reshape(n, h)
    return values


def apply_final_norm(hidden, norm_path, eps):
    w = np.fromfile(norm_path, dtype=np.float32)
    ms = np.mean(hidden.astype(np.float32) ** 2, axis=1, keepdims=True)
    return (hidden * (1.0 / np.sqrt(ms + eps)) * w[None, :]).astype(np.float32)


def read_logits(path):
    hdr = read_u32_header(path, 2)
    n, v = int(hdr[0]), int(hdr[1])
    return np.fromfile(path, dtype=np.float32, offset=8).reshape(n, v)


def read_lm8(path):
    raw = np.fromfile(path, dtype=np.uint32, count=8)
    magic, vocab, hidden, c_fine, total_packed = (int(x) for x in raw[:5])
    assert magic == 0x4C4D3831, hex(magic)
    base = 32
    w = np.fromfile(path, dtype=np.int8, count=vocab * hidden, offset=base).reshape(vocab, hidden)
    scales = np.fromfile(path, dtype=np.float32, count=vocab, offset=base + vocab * hidden)
    return w, scales


def read_bf16_tensor(checkpoint, wanted):
    index = json.loads((Path(checkpoint) / "model.safetensors.index.json").read_text())
    shard = index["weight_map"][wanted]
    path = Path(checkpoint) / shard
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    info = header[wanted]
    start = 8 + n + info["data_offsets"][0]
    count = int(np.prod(info["shape"]))
    raw = np.memmap(path, dtype=np.uint16, mode="r", offset=start, shape=(count,))
    bits = raw.astype(np.uint32) << 16
    return bits.view(np.float32).reshape(info["shape"])


def softmax_metrics(ref, cmp):
    n = ref.shape[0]
    kl = np.empty(n, dtype=np.float64)
    top1 = 0
    for i in range(n):
        a = ref[i].astype(np.float64)
        b = cmp[i].astype(np.float64)
        a -= a.max()
        b -= b.max()
        la = a - math.log(np.exp(a).sum())
        lb = b - math.log(np.exp(b).sum())
        pa = np.exp(la)
        kl[i] = float((pa * (la - lb)).sum())
        top1 += int(ref[i].argmax() == cmp[i].argmax())
    return {
        "positions": n,
        "klMean": float(kl.mean()),
        "klP95": float(np.quantile(kl, 0.95)),
        "klMax": float(kl.max()),
        "top1Agreement": top1 / n,
    }


def fit_codebook(levels, samples, iters=16):
    samples = np.sort(np.asarray(samples, dtype=np.float32))
    centers = np.quantile(samples, (np.arange(levels) + 0.5) / levels).astype(np.float32)
    for _ in range(iters):
        idx = np.abs(samples[:, None] - centers[None, :]).argmin(axis=1)
        for c in range(levels):
            part = samples[idx == c]
            if part.size:
                centers[c] = part.mean()
    centers = centers.astype(np.float16).astype(np.float32)
    return np.sort(centers)


def sample_normalized(W, group=64, cap=1_000_000, seed=7):
    rows, cols = W.shape
    n_groups = cols // group
    total = rows * n_groups
    rng = np.random.default_rng(seed)
    picks = rng.choice(total, size=min(total, cap // group), replace=False)
    out = np.empty(picks.size * group, dtype=np.float32)
    for i, g in enumerate(picks):
        r = int(g) // n_groups
        b = int(g) % n_groups
        block = W[r, b * group : (b + 1) * group]
        m = float(np.abs(block).max())
        out[i * group : (i + 1) * group] = block / (m if m else 1.0)
    return out


def quantize_grouped(W, centers, group=64, scales=None):
    rows, cols = W.shape
    n_groups = cols // group
    out = np.empty_like(W, dtype=np.float32)
    if scales is None:
        scales = np.empty((rows, n_groups), dtype=np.float32)
        for g in range(n_groups):
            block = W[:, g * group : (g + 1) * group]
            scales[:, g] = np.abs(block).max(axis=1)
            scales[:, g][scales[:, g] == 0] = 1.0
    for g in range(n_groups):
        block = W[:, g * group : (g + 1) * group]
        norm = block / scales[:, g : g + 1]
        idx = np.abs(norm[:, :, None] - centers[None, None, :]).argmin(axis=2)
        out[:, g * group : (g + 1) * group] = centers[idx] * scales[:, g : g + 1]
    return out, scales


def gptq_quantize(W, X, centers, group=64, columns=None):
    rows, cols = W.shape
    columns = cols if columns is None else min(columns, cols)
    blocks = cols // group
    scales = np.empty((rows, blocks), dtype=np.float32)
    for g in range(blocks):
        scales[:, g] = np.abs(W[:, g * group : (g + 1) * group]).max(axis=1)
        scales[:, g][scales[:, g] == 0] = 1.0
    H = X.T @ X / X.shape[0]
    damp = 0.01 * float(np.diag(H).mean())
    H = H + np.eye(cols, dtype=np.float32) * damp
    Hinv = np.linalg.inv(H).astype(np.float32)
    t0 = time.time()
    for j in range(columns):
        g = j // group
        scale = scales[:, g]
        norm = W[:, j] / scale
        idx = np.abs(norm[:, None] - centers[None, :]).argmin(axis=1)
        q = centers[idx] * scale
        err = q - W[:, j]
        W[:, j] = q
        if j + 1 < cols:
            W[:, j + 1 :] += np.outer(err, Hinv[j, j + 1 :] / Hinv[j, j])
        if j % 128 == 0:
            print(f"gptq column {j}/{columns} elapsed {time.time() - t0:.1f}s", flush=True)
    return W, scales


def maybe_hadamard(W, X, block=64):
    # Fast Walsh-Hadamard on blocks of the hidden dimension for both X and W.
    def fwht(a):
        a = a.copy()
        h = 1
        n = a.shape[-1]
        while h < n:
            for i in range(0, n, h * 2):
                x = a[..., i : i + h].copy()
                y = a[..., i + h : i + h * 2].copy()
                a[..., i : i + h] = x + y
                a[..., i + h : i + h * 2] = x - y
            h *= 2
        return a / math.sqrt(n)

    cols = W.shape[1]
    for start in range(0, cols, block):
        W[:, start : start + block] = fwht(W[:, start : start + block])
        X[:, start : start + block] = fwht(X[:, start : start + block])
    return W, X


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    X = read_hidden(args.hidden)
    if args.final_norm:
        X = apply_final_norm(X, args.final_norm, args.rms_eps)
    ref = read_logits(args.logits)
    w8, sc8 = read_lm8(args.lm8)
    W_int8 = w8.astype(np.float32) * sc8[:, None]
    logits_int8 = X @ W_int8.T
    report = {"schemaVersion": 1, "positions": int(X.shape[0]), "hidden": int(X.shape[1])}
    report["int8Reconstruction"] = softmax_metrics(ref, logits_int8)
    W = read_bf16_tensor(args.checkpoint, "model.language_model.embed_tokens.weight").astype(np.float32)
    print("loaded", W.shape, flush=True)
    results = {}

    centers_q4 = fit_codebook(16, sample_normalized(W))
    q4, _ = quantize_grouped(W, centers_q4)
    logits_q4 = X @ q4.T
    results["q4_group64"] = softmax_metrics(ref, logits_q4)
    print("q4 done", flush=True)

    centers_q3 = fit_codebook(8, sample_normalized(W))
    q3, _ = quantize_grouped(W, centers_q3)
    results["q3_naive"] = softmax_metrics(ref, X @ q3.T)
    print("q3 naive done", flush=True)

    if args.awq:
        for alpha in (0.3, 0.5):
            act = np.mean(np.abs(X), axis=0) ** alpha
            wei = np.mean(np.abs(W), axis=0) ** (1.0 - alpha)
            s = act / np.maximum(wei, 1e-8)
            s = s / s.mean()
            Wf = W * s[None, :]
            Xf = X / s[None, :]
            centers = fit_codebook(16, sample_normalized(Wf))
            qw, _ = quantize_grouped(Wf, centers)
            results[f"awq_q4_alpha{alpha}"] = softmax_metrics(ref, Xf @ qw.T)
            centers3 = fit_codebook(8, sample_normalized(Wf))
            qw3, _ = quantize_grouped(Wf, centers3)
            results[f"awq_q3_alpha{alpha}"] = softmax_metrics(ref, Xf @ qw3.T)
        print("awq done", flush=True)

    if args.gptq:
        Wg = W.copy()
        Wg, _ = gptq_quantize(Wg, X, centers_q3, columns=args.gptq_columns)
        logits_gptq = X @ Wg.T
        results["gptq_q3"] = softmax_metrics(ref, logits_gptq)
        results["gptq_q3_vs_q4"] = softmax_metrics(logits_q4, logits_gptq)
        np.save(out / "gptq_q3_weights.npy", Wg.astype(np.float16))
        Wg.astype(np.float32).tofile(out / "gptq_q3_weights.f32")
        np.save(out / "logits_q4.npy", logits_q4.astype(np.float16))
        np.save(out / "logits_gptq_q3.npy", logits_gptq.astype(np.float16))
        print("gptq done", flush=True)

    if args.two_bit:
        centers_q2 = fit_codebook(4, sample_normalized(W))
        q2, _ = quantize_grouped(W, centers_q2)
        results["q2_group64"] = softmax_metrics(ref, X @ q2.T)
        print("q2 done", flush=True)

    if args.hadamard:
        Wh, Xh = maybe_hadamard(W.copy(), X.copy())
        centers_q2 = fit_codebook(4, sample_normalized(Wh))
        qh2, _ = quantize_grouped(Wh, centers_q2)
        results["hadamard_q2"] = softmax_metrics(ref, Xh @ qh2.T)
        centers_q4 = fit_codebook(16, sample_normalized(Wh))
        qh4, _ = quantize_grouped(Wh, centers_q4)
        results["hadamard_q4"] = softmax_metrics(ref, Xh @ qh4.T)
        print("hadamard done", flush=True)

    if args.pq:
        # Product quantization: 8-dim subvectors, 4-bit codebooks (2 bits would need 16x more codebooks).
        sub = 8
        levels = 16
        centers = []
        for s in range(0, W.shape[1], sub):
            part = W[:, s : s + sub]
            centers.append(fit_codebook(levels, sample_normalized(part, group=sub, cap=500_000)))
        Wq = np.empty_like(W)
        for s_idx, s in enumerate(range(0, W.shape[1], sub)):
            part = W[:, s : s + sub]
            cb = centers[s_idx]
            idx = np.abs(part[:, :, None] - cb[None, None, :]).argmin(axis=2)
            Wq[:, s : s + sub] = cb[idx]
        results["pq_sub8_4bit"] = softmax_metrics(ref, X @ Wq.T)
        print("pq done", flush=True)

    if args.pq2:
        # 2-bit product quantization: 8-dim subvectors with 4 shared centroids each.
        sub = 8
        levels = 4
        Wq = np.empty_like(W)
        for s in range(0, W.shape[1], sub):
            part = W[:, s : s + sub]
            cb = fit_codebook(levels, sample_normalized(part, group=sub, cap=500_000))
            idx = np.abs(part[:, :, None] - cb[None, None, :]).argmin(axis=2)
            Wq[:, s : s + sub] = cb[idx]
        results["pq_sub8_2bit"] = softmax_metrics(ref, X @ Wq.T)
        print("pq2 done", flush=True)

    if args.lowrank:
        cov = W.T @ W
        vals, vecs = np.linalg.eigh(cov)
        order = np.argsort(vals)[::-1]
        vals = vals[order]
        vecs = vecs[:, order]
        for rank in (32, 64, 128):
            V = vecs[:, :rank]
            U = W @ V
            Wr = U @ V.T
            results[f"lowrank_r{rank}"] = softmax_metrics(ref, X @ Wr.T)
            residual, _ = quantize_grouped(W - Wr, centers_q4)
            results[f"lowrank_r{rank}_q4residual"] = softmax_metrics(ref, X @ (Wr + residual).T)
        print("lowrank done", flush=True)

    report["results"] = results
    (out / "experiment.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

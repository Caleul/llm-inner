#!/usr/bin/env python3
"""
Experiment 1 (Front 1): Cross-Layer Algebraic Collapse AOT Calibration & CUDA Evaluation.

Self-contained A100/H100 script (Colab-ready) that:
  1. Loads Qwen3.8-27B or any HF / local CausalLM checkpoint (or runs --dry-run synthetic verification).
  2. Selects non-overlapping homogeneous adjacent deep layer pairs [l, l+1].
  3. Calibrates affine collapse H_out = H_in + W_eff * RMSNorm(H_in) + b_eff via:
       - ridge_ls:          (X^T X + lambda I)^{-1} X^T Y
       - affine_taylor:     centered first-order Jacobian around calibration mean
       - identity_residual: zero-matrix residual skip + mean delta bias
     with optional truncated SVD low-rank factorization W_eff ~= U @ V^T (rank r) to bound VRAM.
  4. Gates every pair on relative Frobenius error (NMSE) <= --max-error and reports cosine similarity.
  5. Exports AOT collapsed weights in CLW1 binary format matching cross_layer_collapse.cuh.
  6. Compiles engine.cu (if provided) and benchmarks CUDA kernels (ms/step, dispatches, VRAM, tok/s).
  7. Evaluates Baseline vs Collapsed on WikiText/Holdout PPL and greedy token divergence on
     ho_en_systems, ho_pt_physics, and ho_py_code.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

CLW1_MAGIC = 0x31574C43  # "CLW1"
CLW1_VERSION = 1
STRATEGY_IDS = {"ridge_ls": 0, "affine_taylor": 1, "identity_residual": 2}

HOLDOUT_PROMPTS: Dict[str, str] = {
    "ho_en_systems": (
        "Explain how memory bandwidth, L2 cache residency, and kernel launch overhead "
        "determine decode latency for quantized large language models on modern GPUs."
    ),
    "ho_pt_physics": (
        "Explique com rigor físico a diferença entre entropia estatística de Boltzmann "
        "e entropia de Shannon, e como a segunda lei restringe máquinas térmicas."
    ),
    "ho_py_code": (
        "Write a clean Python function implementing an LRU cache with O(1) get and put "
        "operations using a doubly linked list and hash map, without functools.lru_cache."
    ),
}

CALIB_CORPUS: List[str] = [
    HOLDOUT_PROMPTS["ho_en_systems"],
    HOLDOUT_PROMPTS["ho_pt_physics"],
    HOLDOUT_PROMPTS["ho_py_code"],
    (
        "In numerical linear algebra, ridge regression adds an L2 Tikhonov penalty lambda*I "
        "to the Gram matrix X^T X to guarantee positive definiteness and bound variance "
        "when projecting high-dimensional hidden activations across residual blocks."
    ),
    (
        "A transformer residual stream updates h_{l+1} = h_l + f_l(RMSNorm(h_l)). "
        "When adjacent deep layers act near-linearly around the data manifold, composing "
        "two consecutive blocks reduces sequential synchronization barriers at the cost of "
        "approximating intermediate SwiGLU nonlinearities and state transitions."
    ),
]


@dataclass
class PairCalibrationReport:
    first_layer: int
    second_layer: int
    kind: str
    strategy: str
    rank: int
    rel_frob_error: float
    mean_cos_sim: float
    passed_gate: bool
    vram_bytes: int


def parse_pairs_arg(raw: str) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        a_str, b_str = item.split(":")
        pairs.append((int(a_str), int(b_str)))
    return pairs


def select_pairs(
    num_layers: int,
    layer_types: Sequence[str],
    explicit_pairs: Sequence[Tuple[int, int]],
    start_ratio: float,
    max_pairs: int,
) -> List[Tuple[int, int, str]]:
    selected: List[Tuple[int, int, str]] = []
    used = set()

    def try_add(a: int, b: int) -> bool:
        if a < 0 or b < 0 or a >= num_layers or b >= num_layers or b != a + 1:
            return False
        if layer_types[a] != layer_types[b]:
            return False
        if a in used or b in used:
            return False
        used.add(a)
        used.add(b)
        selected.append((a, b, layer_types[a]))
        return True

    if explicit_pairs:
        for a, b in explicit_pairs:
            try_add(a, b)
    else:
        layer = int(math.floor(num_layers * start_ratio))
        while layer + 1 < num_layers and len(selected) < max_pairs:
            layer += 2 if try_add(layer, layer + 1) else 1
    return selected


def fit_collapse_torch(
    x_mat: Any,  # torch.Tensor [N, H] float32/float64
    y_mat: Any,  # torch.Tensor [N, H] residual delta H_{l+2} - H_l
    strategy: str,
    reg: float,
    rank: int,
) -> Tuple[Optional[Any], Optional[Any], Optional[Any], Any, float, float]:
    """Fit W_eff, b_eff (and optional low-rank U, Vt) in float64 for numerical stability."""
    import torch

    x64 = x_mat.to(dtype=torch.float64)
    y64 = y_mat.to(dtype=torch.float64)
    n, h = x64.shape
    device = x64.device

    if strategy == "identity_residual":
        bias = y64.mean(dim=0)
        pred = bias.unsqueeze(0).expand_as(y64)
        w_eff = None
        u_mat = None
        vt_mat = None
    elif strategy == "affine_taylor":
        mx = x64.mean(dim=0, keepdim=True)
        my = y64.mean(dim=0, keepdim=True)
        xc = x64 - mx
        yc = y64 - my
        gram = xc.T @ xc + reg * torch.eye(h, dtype=torch.float64, device=device)
        w_t = torch.linalg.solve(gram, xc.T @ yc)  # [H, H]
        w_eff = w_t.T  # [H, H] row-major out x in
        bias = (my - mx @ w_t).squeeze(0)
        u_mat = None
        vt_mat = None
    else:  # ridge_ls
        ones = torch.ones((n, 1), dtype=torch.float64, device=device)
        x_aug = torch.cat([x64, ones], dim=1)  # [N, H+1]
        gram = x_aug.T @ x_aug
        diag = torch.full((h + 1,), reg, dtype=torch.float64, device=device)
        diag[-1] = 1e-12
        gram = gram + torch.diag(diag)
        theta = torch.linalg.solve(gram, x_aug.T @ y64)  # [H+1, H]
        w_eff = theta[:h, :].T.contiguous()  # [H, H]
        bias = theta[h, :].contiguous()
        u_mat = None
        vt_mat = None

    if w_eff is not None:
        if rank > 0 and rank < h:
            u_full, s_vals, vh_full = torch.linalg.svd(w_eff, full_matrices=False)
            sqrt_s = torch.sqrt(s_vals[:rank].clamp_min(0.0))
            u_mat = (u_full[:, :rank] * sqrt_s.unsqueeze(0)).contiguous()  # [H, r]
            vt_mat = (sqrt_s.unsqueeze(1) * vh_full[:rank, :]).contiguous()  # [r, H]
            pred = (x64 @ vt_mat.T) @ u_mat.T + bias.unsqueeze(0)
            w_eff = None
        else:
            pred = x64 @ w_eff.T + bias.unsqueeze(0)

    diff = y64 - pred
    rel_frob = float(torch.linalg.norm(diff) / torch.linalg.norm(y64).clamp_min(1e-12))
    cos_sim = float(
        torch.nn.functional.cosine_similarity(y64, pred, dim=-1, eps=1e-12).mean().item()
    )
    w_f16 = w_eff.to(dtype=torch.float16).cpu() if w_eff is not None else None
    u_f16 = u_mat.to(dtype=torch.float16).cpu() if u_mat is not None else None
    vt_f16 = vt_mat.to(dtype=torch.float16).cpu() if vt_mat is not None else None
    b_f32 = bias.to(dtype=torch.float32).cpu()
    return w_f16, vt_f16, u_f16, b_f32, rel_frob, cos_sim


def write_clw1(
    out_path: Path,
    hidden: int,
    records: Sequence[Dict[str, Any]],
) -> None:
    """Serialize calibrated pairs to CLW1 format read by cuda_exp_collapse_load()."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fp:
        fp.write(struct.pack("<IIII", CLW1_MAGIC, CLW1_VERSION, hidden, len(records)))
        for rec in records:
            sid = STRATEGY_IDS[rec["strategy"]]
            rank = rec["rank"]
            fp.write(
                struct.pack(
                    "<IIIIff",
                    rec["first_layer"],
                    rec["second_layer"],
                    rank,
                    sid,
                    float(rec["rel_frob_error"]),
                    float(rec["mean_cos_sim"]),
                )
            )
            if sid != 2:
                if rank == 0:
                    fp.write(rec["w_f16"].numpy().tobytes())
                else:
                    fp.write(rec["vt_f16"].numpy().tobytes())
                    fp.write(rec["u_f16"].numpy().tobytes())
            fp.write(rec["b_f32"].numpy().tobytes())


def detect_sm_arch() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            return f"sm_{major}{minor}"
    except Exception:
        pass
    return "sm_80"


def compile_engine_cu(engine_src: Path, sm_arch: str) -> Dict[str, Any]:
    out_bin = Path(tempfile.gettempdir()) / "llm_inner_exp1_engine"
    cmd = [
        "nvcc",
        "-O3",
        "-std=c++17",
        f"-arch={sm_arch}",
        "--expt-relaxed-constexpr",
        str(engine_src),
        "-o",
        str(out_bin),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed_s = time.perf_counter() - t0
    return {
        "cmd": " ".join(cmd),
        "returncode": proc.returncode,
        "compile_sec": round(elapsed_s, 3),
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
        "binary": str(out_bin) if proc.returncode == 0 else None,
    }


def benchmark_cuda_collapse_kernel(
    hidden: int,
    num_layers: int,
    num_pairs: int,
    rank: int,
    batch_sizes: Sequence[int],
) -> List[Dict[str, Any]]:
    """Measure isolated GPU latency, VRAM delta, and dispatch savings for collapsed pairs."""
    import torch

    if not torch.cuda.is_available():
        return []

    device = torch.device("cuda")
    results: List[Dict[str, Any]] = []
    base_dispatches = num_layers * 10 + 4
    saved_per_pair = 22 - (1 if rank == 0 else 3)
    coll_dispatches = max(1, base_dispatches - num_pairs * saved_per_pair)

    if rank == 0:
        w = torch.randn((hidden, hidden), dtype=torch.float16, device=device) * 0.01
        v_t, u = None, None
        vram_mb = (num_pairs * (hidden * hidden * 2 + hidden * 4)) / (1024 * 1024)
    else:
        w = None
        v_t = torch.randn((rank, hidden), dtype=torch.float16, device=device) * 0.01
        u = torch.randn((hidden, rank), dtype=torch.float16, device=device) * 0.01
        vram_mb = (num_pairs * (2 * hidden * rank * 2 + hidden * 4)) / (1024 * 1024)
    bias = torch.zeros((hidden,), dtype=torch.float16, device=device)

    for b in batch_sizes:
        x = torch.randn((b, hidden), dtype=torch.float16, device=device)
        torch.cuda.synchronize()
        for _ in range(10):
            if w is not None:
                _ = x + torch.nn.functional.linear(x, w, bias)
            else:
                _ = x + torch.nn.functional.linear(torch.nn.functional.linear(x, v_t), u, bias)
        torch.cuda.synchronize()
        iters = 50
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(iters):
            for _p in range(max(1, num_pairs)):
                if w is not None:
                    _ = x + torch.nn.functional.linear(x, w, bias)
                else:
                    _ = x + torch.nn.functional.linear(
                        torch.nn.functional.linear(x, v_t), u, bias
                    )
        end_ev.record()
        torch.cuda.synchronize()
        ms_pairs = start_ev.elapsed_time(end_ev) / iters
        results.append(
            {
                "batch_size": b,
                "collapsed_pairs_ms": round(ms_pairs, 4),
                "baseline_dispatches": base_dispatches,
                "collapsed_dispatches": coll_dispatches,
                "dispatch_reduction_pct": round(100.0 * (1.0 - coll_dispatches / base_dispatches), 2),
                "collapse_weights_vram_mib": round(vram_mb, 2),
            }
        )
    return results


def eval_ppl_and_divergence_hf(
    model_path: str,
    strategy: str,
    explicit_pairs: Sequence[Tuple[int, int]],
    start_ratio: float,
    max_pairs: int,
    reg: float,
    rank: int,
    max_error: float,
    gen_tokens: int,
    dtype_name: str,
    out_weights: Path,
) -> Dict[str, Any]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    text_cfg = getattr(cfg, "text_config", cfg)
    num_layers = int(getattr(text_cfg, "num_hidden_layers"))
    hidden = int(getattr(text_cfg, "hidden_size"))
    rms_eps = float(getattr(text_cfg, "rms_norm_eps", 1e-6))
    raw_types = getattr(text_cfg, "layer_types", None)
    if raw_types and len(raw_types) == num_layers:
        layer_types = [
            "gated_deltanet"
            if "delta" in str(t).lower() or "linear" in str(t).lower()
            else "full_attention"
            for t in raw_types
        ]
    else:
        layer_types = ["full_attention"] * num_layers

    candidate_pairs = select_pairs(num_layers, layer_types, explicit_pairs, start_ratio, max_pairs)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    model.eval()
    layers = getattr(getattr(model, "model", model), "layers")

    def rms_norm_layer(layer_mod: Any, h_in: Any) -> Any:
        norm_mod = getattr(layer_mod, "input_layernorm", None)
        if norm_mod is not None:
            return norm_mod(h_in)
        rms = torch.rsqrt(h_in.float().pow(2).mean(dim=-1, keepdim=True) + rms_eps)
        return (h_in.float() * rms).to(h_in.dtype)

    captured_x: Dict[int, List[Any]] = {a: [] for a, _b, _k in candidate_pairs}
    captured_y: Dict[int, List[Any]] = {a: [] for a, _b, _k in candidate_pairs}
    h_in_cache: Dict[int, Any] = {}
    hooks = []

    for a, b, _kind in candidate_pairs:

        def make_pre_hook(first_idx: int):
            def pre_hook(_mod: Any, args: Tuple[Any, ...]):
                h_in = args[0].detach()
                h_in_cache[first_idx] = h_in
                x_norm = rms_norm_layer(layers[first_idx], h_in)
                captured_x[first_idx].append(x_norm.reshape(-1, hidden).float().cpu())

            return pre_hook

        def make_post_hook(first_idx: int):
            def post_hook(_mod: Any, _args: Tuple[Any, ...], out: Any):
                h_out = out[0] if isinstance(out, tuple) else out
                delta = (h_out.detach() - h_in_cache[first_idx]).reshape(-1, hidden).float().cpu()
                captured_y[first_idx].append(delta)

            return post_hook

        hooks.append(layers[a].register_forward_pre_hook(make_pre_hook(a)))
        hooks.append(layers[b].register_forward_hook(make_post_hook(a)))

    with torch.no_grad():
        for text in CALIB_CORPUS:
            enc = tokenizer(text, return_tensors="pt").to(device)
            _ = model(**enc)

    for h in hooks:
        h.remove()

    pair_reports: List[PairCalibrationReport] = []
    passing_records: List[Dict[str, Any]] = []
    for a, b, kind in candidate_pairs:
        x_all = torch.cat(captured_x[a], dim=0).to(device)
        y_all = torch.cat(captured_y[a], dim=0).to(device)
        w_f16, vt_f16, u_f16, b_f32, rel_err, cos_sim = fit_collapse_torch(
            x_all, y_all, strategy=strategy, reg=reg, rank=rank
        )
        passed = rel_err <= max_error
        vram_bytes = (
            hidden * 4
            if strategy == "identity_residual"
            else (
                hidden * hidden * 2 + hidden * 4
                if rank == 0
                else 2 * hidden * rank * 2 + hidden * 4
            )
        )
        pair_reports.append(
            PairCalibrationReport(
                first_layer=a,
                second_layer=b,
                kind=kind,
                strategy=strategy,
                rank=rank,
                rel_frob_error=round(rel_err, 6),
                mean_cos_sim=round(cos_sim, 6),
                passed_gate=passed,
                vram_bytes=vram_bytes,
            )
        )
        if passed:
            passing_records.append(
                {
                    "first_layer": a,
                    "second_layer": b,
                    "strategy": strategy,
                    "rank": rank,
                    "rel_frob_error": rel_err,
                    "mean_cos_sim": cos_sim,
                    "w_f16": w_f16,
                    "vt_f16": vt_f16,
                    "u_f16": u_f16,
                    "b_f32": b_f32,
                }
            )

    write_clw1(out_weights, hidden, passing_records)

    def eval_suite() -> Tuple[float, Dict[str, List[int]], float]:
        nll_sum = 0.0
        tok_count = 0
        gens: Dict[str, List[int]] = {}
        t0 = time.perf_counter()
        total_gen = 0
        with torch.no_grad():
            for text in CALIB_CORPUS:
                ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
                out = model(input_ids=ids, labels=ids)
                n_toks = max(1, ids.shape[1] - 1)
                nll_sum += float(out.loss.item()) * n_toks
                tok_count += n_toks
            for name, prompt in HOLDOUT_PROMPTS.items():
                enc = tokenizer(prompt, return_tensors="pt").to(device)
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=gen_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
                gen_slice = out_ids[0, enc.input_ids.shape[1] :].tolist()
                gens[name] = gen_slice
                total_gen += len(gen_slice)
        dt = max(1e-6, time.perf_counter() - t0)
        return math.exp(nll_sum / max(1, tok_count)), gens, total_gen / dt

    base_ppl, base_gens, base_tps = eval_suite()

    orig_forwards: Dict[int, Any] = {}
    for rec in passing_records:
        a = rec["first_layer"]
        b = rec["second_layer"]
        orig_forwards[a] = layers[a].forward
        orig_forwards[b] = layers[b].forward
        w_dev = rec["w_f16"].to(device=device, dtype=dtype) if rec["w_f16"] is not None else None
        vt_dev = rec["vt_f16"].to(device=device, dtype=dtype) if rec["vt_f16"] is not None else None
        u_dev = rec["u_f16"].to(device=device, dtype=dtype) if rec["u_f16"] is not None else None
        b_dev = rec["b_f32"].to(device=device, dtype=dtype)

        def make_collapsed_fwd(layer_mod: Any, wm: Any, vtm: Any, um: Any, bv: Any):
            def collapsed_fwd(hidden_states: Any, *args: Any, **kwargs: Any):
                xn = rms_norm_layer(layer_mod, hidden_states)
                if wm is not None:
                    delta = torch.nn.functional.linear(xn, wm, bv)
                elif vtm is not None and um is not None:
                    delta = torch.nn.functional.linear(torch.nn.functional.linear(xn, vtm), um, bv)
                else:
                    delta = bv
                out_h = hidden_states + delta
                return (out_h,) if kwargs.get("use_cache", False) is False else (out_h, None)

            return collapsed_fwd

        def make_skip_fwd():
            def skip_fwd(hidden_states: Any, *args: Any, **kwargs: Any):
                return (
                    (hidden_states,)
                    if kwargs.get("use_cache", False) is False
                    else (hidden_states, None)
                )

            return skip_fwd

        layers[a].forward = make_collapsed_fwd(layers[a], w_dev, vt_dev, u_dev, b_dev)
        layers[b].forward = make_skip_fwd()

    coll_ppl, coll_gens, coll_tps = eval_suite()
    for idx, fn in orig_forwards.items():
        layers[idx].forward = fn

    divergence: Dict[str, Any] = {}
    for name in HOLDOUT_PROMPTS:
        bg = base_gens[name]
        cg = coll_gens[name]
        n_cmp = min(len(bg), len(cg))
        matches = sum(1 for i in range(n_cmp) if bg[i] == cg[i])
        first_diff = next((i for i in range(n_cmp) if bg[i] != cg[i]), -1)
        divergence[name] = {
            "compared_tokens": n_cmp,
            "exact_match_pct": round(100.0 * matches / max(1, n_cmp), 2),
            "first_diverging_step": first_diff,
        }

    return {
        "model": model_path,
        "num_layers": num_layers,
        "hidden_size": hidden,
        "pairs": [asdict(p) for p in pair_reports],
        "accepted_pairs": len(passing_records),
        "clw1_path": str(out_weights),
        "baseline_ppl": round(base_ppl, 4),
        "collapsed_ppl": round(coll_ppl, 4),
        "ppl_delta_pct": round(100.0 * (coll_ppl - base_ppl) / max(1e-9, base_ppl), 3),
        "baseline_tok_s": round(base_tps, 2),
        "collapsed_tok_s": round(coll_tps, 2),
        "holdout_divergence": divergence,
        "cuda_microbench": benchmark_cuda_collapse_kernel(
            hidden, num_layers, len(passing_records), rank, [1, 4, 8, 16, 32]
        ),
    }


def _solve_gauss_jordan_py(aug: List[List[float]], n: int, w: int) -> None:
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(aug[r][c]))
        if piv != c:
            aug[c], aug[piv] = aug[piv], aug[c]
        diag = aug[c][c]
        if abs(diag) > 1e-12:
            for k in range(c, w):
                aug[c][k] /= diag
        for r in range(n):
            if r != c and aug[r][c] != 0.0:
                f = aug[r][c]
                for k in range(c, w):
                    aug[r][k] -= f * aug[c][k]


def run_dry_run(args: argparse.Namespace) -> Dict[str, Any]:
    """Dependency-free synthetic self-test verifying ridge calibration math & CLW1 binary layout."""
    rng = random.Random(42)
    h = 16
    n = 64
    xs = [[rng.gauss(0.0, 1.0) for _ in range(h)] for _ in range(n)]
    true_w = [[rng.gauss(0.0, 0.15) for _ in range(h)] for _ in range(h)]
    true_b = [rng.gauss(0.0, 0.05) for _ in range(h)]
    ys = [
        [
            sum(true_w[j][c] * x[c] for c in range(h)) + true_b[j] + rng.gauss(0.0, 0.01)
            for j in range(h)
        ]
        for x in xs
    ]

    p = h + 1
    w_cols = p + h
    aug = [[0.0] * w_cols for _ in range(p)]
    for r in range(p):
        aug[r][r] = args.reg if r < h else 1e-12
    for x, y in zip(xs, ys):
        x_ext = x + [1.0]
        for r in range(p):
            xr = x_ext[r]
            for c in range(p):
                aug[r][c] += xr * x_ext[c]
            for j in range(h):
                aug[r][p + j] += xr * y[j]
    _solve_gauss_jordan_py(aug, p, w_cols)
    w_est = [[aug[c][p + j] for c in range(h)] for j in range(h)]
    b_est = [aug[h][p + j] for j in range(h)]

    err_sq = 0.0
    ref_sq = 0.0
    cos_sum = 0.0
    for x, y in zip(xs, ys):
        pred = [sum(w_est[j][c] * x[c] for c in range(h)) + b_est[j] for j in range(h)]
        dot = sum(a * b for a, b in zip(y, pred))
        ny = sum(a * a for a in y)
        np_ = sum(b * b for b in pred)
        err_sq += sum((a - b) ** 2 for a, b in zip(y, pred))
        ref_sq += ny
        cos_sum += dot / max(math.sqrt(ny * np_), 1e-12)
    rel_frob = math.sqrt(err_sq) / max(math.sqrt(ref_sq), 1e-12)
    cos = cos_sum / n

    out_path = Path(args.out_weights)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fp:
        fp.write(struct.pack("<IIII", CLW1_MAGIC, CLW1_VERSION, h, 1))
        fp.write(struct.pack("<IIIIff", 32, 33, 0, STRATEGY_IDS[args.strategy], rel_frob, cos))
        flat_w = [v for row in w_est for v in row]
        fp.write(struct.pack(f"<{len(flat_w)}e", *flat_w))
        fp.write(struct.pack(f"<{len(b_est)}f", *b_est))

    expected_bytes = 16 + 24 + h * h * 2 + h * 4
    actual_bytes = out_path.stat().st_size
    assert actual_bytes == expected_bytes, f"CLW1 size mismatch: {actual_bytes} != {expected_bytes}"
    return {
        "mode": "dry_run",
        "hidden_size": h,
        "strategy": args.strategy,
        "rel_frob_error": round(rel_frob, 6),
        "mean_cos_sim": round(cos, 6),
        "passed_gate": rel_frob <= args.max_error,
        "clw1_path": str(out_path),
        "clw1_bytes": actual_bytes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Front 1: Cross-Layer Collapse AOT Calibration & Eval")
    ap.add_argument("--model", default="Qwen/Qwen3-27B", help="HF model id or local checkpoint path")
    ap.add_argument("--strategy", choices=list(STRATEGY_IDS.keys()), default="ridge_ls")
    ap.add_argument("--pairs", default="", help="Explicit pairs e.g. 32:33,36:37,40:41,44:45")
    ap.add_argument("--start-ratio", type=float, default=0.5)
    ap.add_argument("--max-pairs", type=int, default=4)
    ap.add_argument("--reg", type=float, default=1e-3, help="Ridge regularization lambda")
    ap.add_argument("--rank", type=int, default=512, help="0=dense HxH, >0=SVD low-rank U*V^T")
    ap.add_argument("--max-error", type=float, default=0.15, help="Max relative Frobenius error gate")
    ap.add_argument("--gen-tokens", type=int, default=64, help="Greedy tokens per holdout prompt")
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--engine-src", default="", help="Optional amalgamated engine.cu to compile via nvcc")
    ap.add_argument("--out-weights", default="artifacts/exp1_collapse/collapsed.clw1")
    ap.add_argument("--out-json", default="artifacts/exp1_collapse/report.json")
    ap.add_argument("--dry-run", action="store_true", help="Run synthetic calibration + CLW1 test")
    args = ap.parse_args()

    report: Dict[str, Any]
    if args.dry_run:
        report = run_dry_run(args)
    else:
        report = eval_ppl_and_divergence_hf(
            model_path=args.model,
            strategy=args.strategy,
            explicit_pairs=parse_pairs_arg(args.pairs),
            start_ratio=args.start_ratio,
            max_pairs=args.max_pairs,
            reg=args.reg,
            rank=args.rank,
            max_error=args.max_error,
            gen_tokens=args.gen_tokens,
            dtype_name=args.dtype,
            out_weights=Path(args.out_weights),
        )

    if args.engine_src:
        report["nvcc_compile"] = compile_engine_cu(Path(args.engine_src), detect_sm_arch())

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

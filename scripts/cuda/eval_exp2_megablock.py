#!/usr/bin/env python3
"""
Experiment 2 (Front 2): Vertical SRAM Megablock + Piecewise-Linear Activation
Self-contained A100/H100 (Colab-ready) benchmark & quality evaluation script.

Evaluates:
  - Compiler lowering & nvcc compilation of amalgamated engine.cu for
    blockDepth in {1, 2, 4} and activationMode in {exact_silu, pwl_3seg, pwl_5seg, hard_swish}.
  - Real CUDA GPU kernel benchmark (ms/step, tok/s, HBM traffic reduction, peak VRAM,
    numerical max error vs baseline RMSNorm + Gate/Up SwiGLU + W_down residual).
  - End-to-end Qwen3.8-27B quality evaluation (PPL, greedy token match rate & first
    divergence token vs exact SiLU baseline) on holdout prompts:
    ho_en_systems, ho_pt_physics, ho_py_code.

Usage (Colab A100/H100):
  python3 scripts/cuda/eval_exp2_megablock.py \
      --checkpoint /content/checkpoints/Qwen3.8-27B-original \
      --depths 1,2,4 \
      --modes exact_silu,pwl_3seg,pwl_5seg,hard_swish \
      --batches 1,8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PWL_MODE_CODES: dict[str, int] = {
    "exact_silu": 0,
    "pwl_3seg": 1,
    "pwl_5seg": 2,
    "hard_swish": 3,
    "relu_approx": 4,
}

# Bit-matched to src/compiler/passes/vertical-sram-megablock.planner.ts
# and src/compiler/codegen/templates/cuda/experiments/vertical_sram_megablock.cuh
PWL3_SEGS: list[tuple[float, float, float]] = [
    (-1.1, -0.082321, -0.452767),
    (0.6, 0.399475, 0.077209),
    (3.75, 1.089875, -0.337031),
]
PWL5_SEGS: list[tuple[float, float, float]] = [
    (-2.1, -0.067383, -0.370608),
    (-0.9, -0.059202, -0.353427),
    (0.25, 0.348426, 0.013438),
    (1.5, 0.900654, -0.124619),
    (4.5, 1.091213, -0.410457),
]

HOLDOUT_PROMPTS: dict[str, str] = {
    "ho_en_systems": (
        "Explain the physical limits of keeping transformer activations versus quantized "
        "weights resident in GPU on-chip SRAM (shared memory) during autoregressive LLM "
        "decoding on NVIDIA A100 and H100 GPUs. Compare memory bandwidth utilization, "
        "kernel launch overhead, and cross-SM synchronization barriers."
    ),
    "ho_pt_physics": (
        "Explique com rigor físico a relação entre a segunda lei da termodinâmica, "
        "entropia estatística de Boltzmann e o limite de Landauer para dissipação de "
        "energia em computação irreversível. Inclua as equações principais e um exemplo "
        "numérico à temperatura ambiente."
    ),
    "ho_py_code": (
        "Write a clean, thread-safe Python 3.11 implementation of an LRU cache with "
        "per-entry TTL expiration, O(1) get/put operations using an intrusive doubly "
        "linked list, and a short self-test verifying eviction order and expiry."
    ),
}

# Qwen3.8-27B architectural defaults (overridden automatically when checkpoint config.json exists)
DEFAULT_MODEL_DIMS = {
    "num_layers": 64,
    "hidden": 5120,
    "inter": 17408,
    "sb_weights": 512,
    "sb_bytes": 272,
}


@dataclass
class KernelBenchResult:
    mode: str
    block_depth: int
    batch_b: int
    sram_kb: int
    used_megablock: bool
    baseline_ms_per_step: float
    megablock_ms_per_step: float
    speedup: float
    baseline_tok_s: float
    megablock_tok_s: float
    act_hbm_baseline_mb: float
    act_hbm_megablock_mb: float
    act_hbm_reduction_pct: float
    total_hbm_baseline_gb: float
    total_hbm_megablock_gb: float
    total_hbm_reduction_pct: float
    max_abs_diff_vs_base: float
    vram_used_gb: float


@dataclass
class QualityPromptResult:
    prompt_id: str
    ppl: float
    delta_ppl: float
    token_match_rate: float
    exact_prefix_tokens: int
    first_div_token: int
    generated_tokens: int


def eval_pwl_scalar(x: float, mode: str) -> float:
    if mode == "exact_silu":
        return x / (1.0 + math.exp(-x))
    if mode == "pwl_3seg":
        if x <= -5.5:
            return 0.0
        for knot, slope, bias in PWL3_SEGS:
            if x <= knot:
                return slope * x + bias
        return x
    if mode == "pwl_5seg":
        if x <= -5.5:
            return 0.0
        for knot, slope, bias in PWL5_SEGS:
            if x <= knot:
                return slope * x + bias
        return x
    if mode == "hard_swish":
        if x <= -3.0:
            return 0.0
        if x >= 3.0:
            return x
        return x * (x + 3.0) / 6.0
    return x if x > 0.0 else 0.0


def verify_pwl_math() -> dict[str, dict[str, float]]:
    report: dict[str, dict[str, float]] = {}
    steps = 2400
    for mode in PWL_MODE_CODES:
        max_abs = 0.0
        sum_sq = 0.0
        for i in range(steps + 1):
            x = -6.0 + 12.0 * i / steps
            ref = eval_pwl_scalar(x, "exact_silu")
            err = abs(ref - eval_pwl_scalar(x, mode))
            max_abs = max(max_abs, err)
            sum_sq += err * err
        report[mode] = {
            "max_abs_error": round(max_abs, 6),
            "rmse": round(math.sqrt(sum_sq / (steps + 1)), 6),
        }
    return report


def detect_gpu_arch() -> tuple[str, str, int]:
    """Return (gpu_name, nvcc_arch, default_sram_kb)."""
    if shutil.which("nvidia-smi") is None:
        return ("NO_GPU", "sm_80", 164)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            text=True,
        ).strip()
        first = out.splitlines()[0]
        name, cap = [p.strip() for p in first.split(",", 1)]
        major, minor = cap.split(".")
        arch = f"sm_{major}{minor}"
        sram_kb = 228 if int(major) >= 9 else 164
        return (name, arch, sram_kb)
    except Exception:
        return ("UNKNOWN_CUDA_GPU", "sm_80", 164)


def build_cuda_microbench_source(
    templates_dir: Path,
    dims: dict[str, int],
    mode: str,
    block_depth: int,
    sram_kb: int,
    use_tc: int,
) -> str:
    """Amalgamate minimal self-contained CUDA MLP Megablock microbenchmark harness."""
    cuda_common = (templates_dir / "cuda" / "cuda_common.cuh").read_text()
    cuda_sb512 = (templates_dir / "cuda" / "cuda_sb512_kernels.cuh").read_text()
    cuda_attn = (templates_dir / "cuda" / "cuda_attn_kernels.cuh").read_text()
    cuda_exp2 = (
        templates_dir / "cuda" / "experiments" / "vertical_sram_megablock.cuh"
    ).read_text()
    pwl_code = PWL_MODE_CODES[mode]

    harness = f"""
/* Auto-generated Exp2 Vertical SRAM Megablock A100/H100 benchmark harness. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#define MODEL_NAME "qwen3.8-27b-exp2-bench"
#define NUM_LAYERS {dims['num_layers']}
#define NUM_FULL_ATTN_LAYERS {dims['num_layers'] // 4}
#define NUM_DELTANET_LAYERS {dims['num_layers'] - dims['num_layers'] // 4}
#define HIDDEN {dims['hidden']}
#define INTER {dims['inter']}
#define VOCAB 248320
#define RMS_EPS 1e-6f
#define L2_EPS 1e-6f
#define HAS_DELTANET 0
#define HAS_ATTN_OUTPUT_GATE 1
#define DELTA_KH 16
#define DELTA_VH 48
#define DELTA_V_PER_K 3
#define DELTA_HD 128
#define DELTA_KS 2048
#define DELTA_VS 6144
#define DELTA_QKV 10240
#define DELTA_CONV 4
#define ATTN_QH 24
#define ATTN_KVH 4
#define ATTN_GRP 6
#define ATTN_HD 256
#define ATTN_QPACK 12288
#define ATTN_KVS 1024
#define ROPE_DIM 64
#define ROPE_HALF 32
#define MAX_B 16
#define ENABLE_VERTICAL_SRAM_MEGABLOCK 1
#define MEGABLOCK_DEPTH {block_depth}
#define MEGABLOCK_SRAM_KB {sram_kb}
#define MEGABLOCK_USE_TC {use_tc}
#define PWL_ACT_MODE {pwl_code}

{cuda_common}
{cuda_sb512}
{cuda_attn}
{cuda_exp2}

static void init_sb512_random(uint4 *hSB, __half *hCB, uint32_t rows, uint32_t nSB, uint32_t seed) {{
    for (int i = 0; i < 16; i++) {{
        float v = ((float)i - 7.5f) * 0.08f;
        hCB[i] = __float2half(v);
    }}
    uint32_t s = seed;
    size_t totalWords = (size_t)rows * (size_t)nSB * 17u;
    for (size_t i = 0; i < totalWords; i++) {{
        if ((i % 17u) == 0u) {{
            __half sc = __float2half(0.05f);
            uint16_t bits;
            memcpy(&bits, &sc, 2);
            uint32_t pair = (uint32_t)bits | ((uint32_t)bits << 16);
            hSB[i] = make_uint4(pair, pair, pair, pair);
        }} else {{
            s = s * 1664525u + 1013904223u; uint32_t x = s;
            s = s * 1664525u + 1013904223u; uint32_t y = s;
            s = s * 1664525u + 1013904223u; uint32_t z = s;
            s = s * 1664525u + 1013904223u; uint32_t w = s;
            hSB[i] = make_uint4(x, y, z, w);
        }}
    }}
}}

int main(int argc, char **argv) {{
    uint32_t B = (argc > 1) ? (uint32_t)atoi(argv[1]) : 1u;
    int warmup = 5, iters = 20;
    uint32_t nInSB = HIDDEN / 512u;
    uint32_t nDownSB = INTER / 512u;

    size_t gateBytes = (size_t)INTER * nInSB * 17u * sizeof(uint4);
    size_t downBytes = (size_t)HIDDEN * nDownSB * 17u * sizeof(uint4);

    uint4 *hGate = (uint4 *)malloc(gateBytes);
    uint4 *hUp   = (uint4 *)malloc(gateBytes);
    uint4 *hDown = (uint4 *)malloc(downBytes);
    __half hCBG[16], hCBU[16], hCBD[16];
    init_sb512_random(hGate, hCBG, INTER, nInSB, 11u);
    init_sb512_random(hUp,   hCBU, INTER, nInSB, 29u);
    init_sb512_random(hDown, hCBD, HIDDEN, nDownSB, 47u);

    float *hR = (float *)malloc((size_t)B * HIDDEN * sizeof(float));
    float *hNorm = (float *)malloc((size_t)HIDDEN * sizeof(float));
    for (size_t i = 0; i < (size_t)B * HIDDEN; i++) hR[i] = sinf((float)i * 0.013f) * 0.5f;
    for (uint32_t i = 0; i < HIDDEN; i++) hNorm[i] = 1.0f;

    uint4 *dGate, *dUp, *dDown;
    __half *dCBG, *dCBU, *dCBD, *dXnXT, *dActXT;
    float *dR, *dNorm, *dOutBase, *dOutMega;
    CUDA_CHECK(cudaMalloc(&dGate, gateBytes));
    CUDA_CHECK(cudaMalloc(&dUp, gateBytes));
    CUDA_CHECK(cudaMalloc(&dDown, downBytes));
    CUDA_CHECK(cudaMalloc(&dCBG, 16 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dCBU, 16 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dCBD, 16 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dXnXT, (size_t)HIDDEN * B * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dActXT, (size_t)INTER * B * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dR, (size_t)B * HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dNorm, (size_t)HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOutBase, (size_t)B * HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dOutMega, (size_t)B * HIDDEN * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(dGate, hGate, gateBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dUp, hUp, gateBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dDown, hDown, downBytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dCBG, hCBG, 16 * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dCBU, hCBU, 16 * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dCBD, hCBD, 16 * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dR, hR, (size_t)B * HIDDEN * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dNorm, hNorm, (size_t)HIDDEN * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    /* Baseline: RMSNorm -> Gate/Up SwiGLU -> W_down Residual */
    for (int i = 0; i < warmup; i++) {{
        cuda_rmsnorm_to_xt<<<B, 256>>>(dR, dNorm, dXnXT, HIDDEN, B, B);
        cuda_sb512_gate_up_swiglu<<<dim3((INTER + 3u) / 4u, B), 128>>>(
            dGate, dCBG, dUp, dCBU, dXnXT, dActXT, INTER, nInSB, B, B);
        cuda_sb512_res_epilogue<<<dim3((HIDDEN + 3u) / 4u, B), 128>>>(
            dDown, dCBD, dActXT, dR, dOutBase, HIDDEN, nDownSB, B, B);
    }}
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < iters; i++) {{
        cuda_rmsnorm_to_xt<<<B, 256>>>(dR, dNorm, dXnXT, HIDDEN, B, B);
        cuda_sb512_gate_up_swiglu<<<dim3((INTER + 3u) / 4u, B), 128>>>(
            dGate, dCBG, dUp, dCBU, dXnXT, dActXT, INTER, nInSB, B, B);
        cuda_sb512_res_epilogue<<<dim3((HIDDEN + 3u) / 4u, B), 128>>>(
            dDown, dCBD, dActXT, dR, dOutBase, HIDDEN, nDownSB, B, B);
    }}
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float baseMsTotal = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&baseMsTotal, ev0, ev1));
    float baseLayerMs = baseMsTotal / (float)iters;

    /* Megablock SRAM-resident MLP + PWL */
    size_t smemBytes = cuda_megablock_mlp_smem_bytes(B);
    int usedMega = 0;
    float megaLayerMs = baseLayerMs;
    if (smemBytes <= (size_t)MEGABLOCK_SRAM_KB * 1024u) {{
        cudaError_t attrErr = cudaSuccess;
        if (smemBytes > 48u * 1024u) {{
            attrErr = cudaFuncSetAttribute(
                cuda_sram_megablock_mlp_pwl_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)smemBytes);
        }}
        if (attrErr == cudaSuccess) {{
            usedMega = 1;
            for (int i = 0; i < warmup; i++) {{
                CUDA_CHECK(cudaMemcpyAsync(dOutMega, dR, (size_t)B * HIDDEN * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
                cuda_sram_megablock_mlp_pwl_kernel<<<nDownSB, 128, smemBytes>>>(
                    dR, dNorm, dGate, dCBG, dUp, dCBU, dDown, dCBD, dOutMega, nInSB, nDownSB, B);
            }}
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int i = 0; i < iters; i++) {{
                CUDA_CHECK(cudaMemcpyAsync(dOutMega, dR, (size_t)B * HIDDEN * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
                cuda_sram_megablock_mlp_pwl_kernel<<<nDownSB, 128, smemBytes>>>(
                    dR, dNorm, dGate, dCBG, dUp, dCBU, dDown, dCBD, dOutMega, nInSB, nDownSB, B);
            }}
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float megaMsTotal = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&megaMsTotal, ev0, ev1));
            megaLayerMs = megaMsTotal / (float)iters;
        }} else {{
            (void)cudaGetLastError();
        }}
    }}

    float maxDiff = 0.0f;
    if (usedMega) {{
        float *hBase = (float *)malloc((size_t)B * HIDDEN * sizeof(float));
        float *hMega = (float *)malloc((size_t)B * HIDDEN * sizeof(float));
        CUDA_CHECK(cudaMemcpy(hBase, dOutBase, (size_t)B * HIDDEN * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hMega, dOutMega, (size_t)B * HIDDEN * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < (size_t)B * HIDDEN; i++) {{
            float d = fabsf(hBase[i] - hMega[i]);
            if (d > maxDiff) maxDiff = d;
        }}
        free(hBase); free(hMega);
    }}

    size_t freeMem = 0, totalMem = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeMem, &totalMem));
    double usedGb = (double)(totalMem - freeMem) / (1024.0 * 1024.0 * 1024.0);
    printf("{{\\"used_megablock\\":%d,\\"base_layer_ms\\":%.4f,\\"mega_layer_ms\\":%.4f,"
           "\\"max_abs_diff\\":%.6f,\\"smem_bytes\\":%zu,\\"vram_used_gb\\":%.3f}}\\n",
           usedMega, baseLayerMs, megaLayerMs, maxDiff, smemBytes, usedGb);
    return 0;
}}
"""
    return harness


def compute_hbm_traffic(dims: dict[str, int], batch_b: int) -> tuple[float, float, float, float]:
    """Return (act_base_mb, act_mega_mb, total_base_gb, total_mega_gb) per 64L step."""
    L = dims["num_layers"]
    H = dims["hidden"]
    I = dims["inter"]
    # Baseline MLP activation traffic per layer:
    #   write dXnXT (B*H*2) + read dXnXT (B*H*2) + write dActXT (B*I*2) + read dActXT (B*I*2)
    #   + read dR (B*H*4) + write dH (B*H*4)
    act_base_layer = batch_b * (H * 4 + I * 4 + H * 8)
    # Megablock eliminates dXnXT and dActXT global round-trips completely;
    # still reads dR once (cached in L2 across 34 blocks) + copies/accumulates dH:
    act_mega_layer = batch_b * (H * 8)
    act_base_mb = (act_base_layer * L) / (1024.0 ** 2)
    act_mega_mb = (act_mega_layer * L) / (1024.0 ** 2)

    # Full layer Q4 SB512 weight streaming (MLP 3*H*I + Attn/DeltaNet ~4*H*H) MUST still come from HBM:
    bytes_per_w = dims["sb_bytes"] / dims["sb_weights"]
    weights_per_layer = (3 * H * I + 4 * H * H) * bytes_per_w
    weights_step_gb = (weights_per_layer * L) / (1024.0 ** 3)
    return (
        act_base_mb,
        act_mega_mb,
        weights_step_gb + act_base_mb / 1024.0,
        weights_step_gb + act_mega_mb / 1024.0,
    )


def compile_amalgamated_engine(
    repo_root: Path,
    checkpoint: str | None,
    depth: int,
    mode: str,
    sram_kb: int,
    arch: str,
) -> dict[str, Any]:
    """Compile real amalgamated engine.cu via llm-inner compiler + nvcc if bun & nvcc are available."""
    if not checkpoint or shutil.which("bun") is None or shutil.which("nvcc") is None:
        return {"compiled": False, "reason": "bun/nvcc/checkpoint unavailable"}
    with tempfile.TemporaryDirectory(prefix=f"exp2_d{depth}_{mode}_") as tmp:
        out_dir = Path(tmp)
        cmd = [
            "bun",
            "run",
            "src/cli/commands/compile.main.ts",
            checkpoint,
            "--backend",
            "cuda",
            "--megablock",
            "--megablock-depth",
            str(depth),
            "--pwl-act",
            mode,
            "--sram-kb",
            str(sram_kb),
            "--out",
            str(out_dir),
        ]
        res = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True)
        if res.returncode != 0:
            return {"compiled": False, "reason": f"compiler failed: {res.stderr.strip()[:300]}"}
        engine_cu = next(out_dir.rglob("engine.cu"), None)
        if engine_cu is None:
            return {"compiled": False, "reason": "engine.cu not found in compiler output"}
        bin_path = out_dir / "engine_cuda"
        nvcc_cmd = [
            "nvcc",
            "-O3",
            "-std=c++17",
            f"-arch={arch}",
            "--expt-relaxed-constexpr",
            str(engine_cu),
            "-o",
            str(bin_path),
        ]
        nv = subprocess.run(nvcc_cmd, capture_output=True, text=True)
        return {
            "compiled": nv.returncode == 0,
            "engine_cu_bytes": engine_cu.stat().st_size,
            "nvcc_cmd": " ".join(nvcc_cmd),
            "stderr": nv.stderr.strip()[:400],
        }


def run_cuda_microbench(
    templates_dir: Path,
    dims: dict[str, int],
    depths: list[int],
    modes: list[str],
    batches: list[int],
    sram_kb: int,
    arch: str,
) -> list[KernelBenchResult]:
    results: list[KernelBenchResult] = []
    if shutil.which("nvcc") is None:
        print("[warn] nvcc not found; skipping live CUDA microbenchmark.")
        return results

    with tempfile.TemporaryDirectory(prefix="exp2_microbench_") as tmp:
        tmp_dir = Path(tmp)
        for depth in depths:
            for mode in modes:
                src = build_cuda_microbench_source(
                    templates_dir, dims, mode, depth, sram_kb, use_tc=1
                )
                cu_file = tmp_dir / f"bench_d{depth}_{mode}.cu"
                exe_file = tmp_dir / f"bench_d{depth}_{mode}"
                cu_file.write_text(src)
                nv = subprocess.run(
                    [
                        "nvcc",
                        "-O3",
                        "-std=c++17",
                        f"-arch={arch}",
                        "--expt-relaxed-constexpr",
                        str(cu_file),
                        "-o",
                        str(exe_file),
                    ],
                    capture_output=True,
                    text=True,
                )
                if nv.returncode != 0:
                    print(f"[error] nvcc failed for depth={depth} mode={mode}:\n{nv.stderr}")
                    continue

                for batch_b in batches:
                    run = subprocess.run(
                        [str(exe_file), str(batch_b)], capture_output=True, text=True
                    )
                    if run.returncode != 0:
                        print(f"[error] bench failed B={batch_b}: {run.stderr}")
                        continue
                    data = json.loads(run.stdout.strip().splitlines()[-1])
                    base_step = data["base_layer_ms"] * dims["num_layers"]
                    mega_step = data["mega_layer_ms"] * dims["num_layers"]
                    act_b, act_m, tot_b, tot_m = compute_hbm_traffic(dims, batch_b)
                    results.append(
                        KernelBenchResult(
                            mode=mode,
                            block_depth=depth,
                            batch_b=batch_b,
                            sram_kb=sram_kb,
                            used_megablock=bool(data["used_megablock"]),
                            baseline_ms_per_step=round(base_step, 3),
                            megablock_ms_per_step=round(mega_step, 3),
                            speedup=round(base_step / max(mega_step, 1e-6), 4),
                            baseline_tok_s=round(batch_b * 1000.0 / max(base_step, 1e-6), 2),
                            megablock_tok_s=round(batch_b * 1000.0 / max(mega_step, 1e-6), 2),
                            act_hbm_baseline_mb=round(act_b, 2),
                            act_hbm_megablock_mb=round(act_m, 2),
                            act_hbm_reduction_pct=round(100.0 * (1.0 - act_m / act_b), 2),
                            total_hbm_baseline_gb=round(tot_b, 3),
                            total_hbm_megablock_gb=round(tot_m, 3),
                            total_hbm_reduction_pct=round(100.0 * (1.0 - tot_m / tot_b), 3),
                            max_abs_diff_vs_base=float(data["max_abs_diff"]),
                            vram_used_gb=float(data["vram_used_gb"]),
                        )
                    )
    return results


def make_torch_pwl_fn(torch_mod: Any, mode: str) -> Any:
    """Bit-matched PyTorch activation hook matching cuda_pwl_act()."""
    if mode == "exact_silu":
        return torch_mod.nn.functional.silu

    def _pwl_fn(x: Any) -> Any:
        xf = x.float()
        if mode == "pwl_3seg":
            y = xf.clone()
            y = torch_mod.where(xf <= 3.75, 1.089875 * xf - 0.337031, y)
            y = torch_mod.where(xf <= 0.6, 0.399475 * xf + 0.077209, y)
            y = torch_mod.where(xf <= -1.1, -0.082321 * xf - 0.452767, y)
            y = torch_mod.where(xf <= -5.5, torch_mod.zeros_like(xf), y)
            return y.to(x.dtype)
        if mode == "pwl_5seg":
            y = xf.clone()
            y = torch_mod.where(xf <= 4.5, 1.091213 * xf - 0.410457, y)
            y = torch_mod.where(xf <= 1.5, 0.900654 * xf - 0.124619, y)
            y = torch_mod.where(xf <= 0.25, 0.348426 * xf + 0.013438, y)
            y = torch_mod.where(xf <= -0.9, -0.059202 * xf - 0.353427, y)
            y = torch_mod.where(xf <= -2.1, -0.067383 * xf - 0.370608, y)
            y = torch_mod.where(xf <= -5.5, torch_mod.zeros_like(xf), y)
            return y.to(x.dtype)
        if mode == "hard_swish":
            return (xf * torch_mod.clamp((xf + 3.0) / 6.0, 0.0, 1.0)).to(x.dtype)
        return torch_mod.relu(x)

    return _pwl_fn


def run_quality_eval(
    checkpoint: str,
    modes: list[str],
    max_new_tokens: int,
) -> dict[str, Any]:
    """Evaluate PPL and greedy token match/divergence on Qwen3.8-27B holdout prompts."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[quality] Loading checkpoint {checkpoint} on CUDA...")
    tok = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    mlp_modules = [
        m for _, m in model.named_modules() if hasattr(m, "act_fn") and callable(m.act_fn)
    ]
    orig_acts = [m.act_fn for m in mlp_modules]
    print(f"[quality] Hooked {len(mlp_modules)} MLP act_fn modules.")

    baseline_tokens: dict[str, list[int]] = {}
    baseline_ppls: dict[str, float] = {}
    eval_modes = ["exact_silu"] + [m for m in modes if m != "exact_silu"]
    report: dict[str, Any] = {}

    for mode in eval_modes:
        fn = make_torch_pwl_fn(torch, mode)
        for m, orig in zip(mlp_modules, orig_acts):
            m.act_fn = orig if mode == "exact_silu" else fn

        prompt_rows: list[dict[str, Any]] = []
        nll_sum = 0.0
        tok_count = 0
        for pid, prompt in HOLDOUT_PROMPTS.items():
            enc = tok(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model(**enc, labels=enc["input_ids"])
                ppl = float(math.exp(min(float(out.loss.item()), 50.0)))
                nll_sum += float(out.loss.item()) * enc["input_ids"].shape[1]
                tok_count += int(enc["input_ids"].shape[1])

                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tok.eos_token_id,
                )
            gen_ids = gen[0, enc["input_ids"].shape[1] :].tolist()
            if mode == "exact_silu":
                baseline_tokens[pid] = gen_ids
                baseline_ppls[pid] = ppl

            ref_ids = baseline_tokens[pid]
            n = min(len(gen_ids), len(ref_ids))
            matches = sum(1 for a, b in zip(gen_ids[:n], ref_ids[:n]) if a == b)
            prefix = 0
            while prefix < n and gen_ids[prefix] == ref_ids[prefix]:
                prefix += 1
            first_div = -1 if prefix == n else prefix
            prompt_rows.append(
                asdict(
                    QualityPromptResult(
                        prompt_id=pid,
                        ppl=round(ppl, 4),
                        delta_ppl=round(ppl - baseline_ppls[pid], 4),
                        token_match_rate=round(matches / max(n, 1), 4),
                        exact_prefix_tokens=prefix,
                        first_div_token=first_div,
                        generated_tokens=len(gen_ids),
                    )
                )
            )
        agg_ppl = math.exp(min(nll_sum / max(tok_count, 1), 50.0))
        peak_vram = (
            torch.cuda.max_memory_allocated() / (1024.0 ** 3) if torch.cuda.is_available() else 0.0
        )
        report[mode] = {
            "aggregate_ppl": round(agg_ppl, 4),
            "peak_vram_gb": round(peak_vram, 3),
            "prompts": prompt_rows,
        }

    for m, orig in zip(mlp_modules, orig_acts):
        m.act_fn = orig
    return report


def load_model_dims(checkpoint: str | None) -> dict[str, int]:
    dims = dict(DEFAULT_MODEL_DIMS)
    if checkpoint:
        cfg_path = Path(checkpoint) / "config.json"
        if cfg_path.exists():
            raw = json.loads(cfg_path.read_text())
            tc = raw.get("text_config", raw)
            dims["num_layers"] = int(tc.get("num_hidden_layers", dims["num_layers"]))
            dims["hidden"] = int(tc.get("hidden_size", dims["hidden"]))
            dims["inter"] = int(tc.get("intermediate_size", dims["inter"]))
    return dims


def print_summary(
    gpu_info: tuple[str, str, int],
    pwl_math: dict[str, dict[str, float]],
    kernel_rows: list[KernelBenchResult],
    quality: dict[str, Any],
) -> None:
    print(f"\n=== Exp 2: Vertical SRAM Megablock + PWL Eval ({gpu_info[0]} / {gpu_info[1]}) ===")
    print("\n1) PWL SiLU Numerical Error on [-6, 6]:")
    print("| Mode | Max Abs Error | RMSE |")
    print("|---|---:|---:|")
    for mode, m in pwl_math.items():
        print(f"| `{mode}` | {m['max_abs_error']:.6f} | {m['rmse']:.6f} |")

    if kernel_rows:
        print("\n2) CUDA Kernel Benchmark (64L MLP projection):")
        print(
            "| Depth | Mode | B | SRAM | Base ms/step | Mega ms/step | Speedup | "
            "Mega tok/s | Act HBM Saved | Total HBM Saved | MaxDiff |"
        )
        print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in kernel_rows:
            print(
                f"| {r.block_depth} | `{r.mode}` | {r.batch_b} | {r.sram_kb}KB | "
                f"{r.baseline_ms_per_step:.2f} | {r.megablock_ms_per_step:.2f} | "
                f"{r.speedup:.2f}x | {r.megablock_tok_s:.1f} | {r.act_hbm_reduction_pct:.1f}% | "
                f"{r.total_hbm_reduction_pct:.2f}% | {r.max_abs_diff_vs_base:.4f} |"
            )

    if quality:
        print("\n3) Qwen3.8-27B End-to-End Quality (Holdout Prompts):")
        print("| Mode | Agg PPL | Prompt | PPL | dPPL | Match | Prefix | FirstDiv |")
        print("|---|---:|---|---:|---:|---:|---:|---:|")
        for mode, q in quality.items():
            for p in q["prompts"]:
                print(
                    f"| `{mode}` | {q['aggregate_ppl']:.4f} | `{p['prompt_id']}` | "
                    f"{p['ppl']:.4f} | {p['delta_ppl']:+.4f} | "
                    f"{100.0 * p['token_match_rate']:.1f}% | {p['exact_prefix_tokens']} | "
                    f"{p['first_div_token']} |"
                )


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate Exp2 Vertical SRAM Megablock on A100/H100")
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--checkpoint", default=None, help="Path or HF ID for Qwen3.8-27B")
    ap.add_argument("--depths", default="1,2,4")
    ap.add_argument("--modes", default="exact_silu,pwl_3seg,pwl_5seg,hard_swish")
    ap.add_argument("--batches", default="1,8")
    ap.add_argument("--sram-kb", type=int, default=0, help="0 = auto (164 A100 / 228 H100)")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--skip-nvcc", action="store_true")
    ap.add_argument("--skip-quality", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-json", default="artifacts/exp2_megablock_report.json")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    templates_dir = repo_root / "src" / "compiler" / "codegen" / "templates"
    depths = [int(x) for x in args.depths.split(",") if x.strip()]
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    dims = load_model_dims(args.checkpoint)
    gpu_info = detect_gpu_arch()
    sram_kb = args.sram_kb if args.sram_kb > 0 else gpu_info[2]

    pwl_math = verify_pwl_math()
    compile_checks: list[dict[str, Any]] = []
    kernel_rows: list[KernelBenchResult] = []
    quality: dict[str, Any] = {}

    if not args.dry_run and not args.skip_nvcc:
        for depth in depths:
            for mode in modes:
                compile_checks.append(
                    {
                        "depth": depth,
                        "mode": mode,
                        **compile_amalgamated_engine(
                            repo_root, args.checkpoint, depth, mode, sram_kb, gpu_info[1]
                        ),
                    }
                )
        kernel_rows = run_cuda_microbench(
            templates_dir, dims, depths, modes, batches, sram_kb, gpu_info[1]
        )

    if not args.dry_run and not args.skip_quality and args.checkpoint:
        quality = run_quality_eval(args.checkpoint, modes, args.max_new_tokens)

    print_summary(gpu_info, pwl_math, kernel_rows, quality)

    out_path = repo_root / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "gpu": {"name": gpu_info[0], "arch": gpu_info[1], "sram_kb": sram_kb},
        "model_dims": dims,
        "pwl_math": pwl_math,
        "compile_checks": compile_checks,
        "kernel_bench": [asdict(r) for r in kernel_rows],
        "quality_eval": quality,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[done] Wrote report to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

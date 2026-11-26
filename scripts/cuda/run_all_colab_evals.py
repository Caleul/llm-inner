#!/usr/bin/env python3
"""
Unified Colab / NVIDIA A100-H100 evaluation orchestrator for llm-inner compiler fronts:
  - Baseline CUDA (V3C: DeltaNet Chunkwise WY + Epilogue + AOT 0-ULP + Exact INT8 lm_head)
  - Exp 1: Cross-Layer Collapse with Selective Linearization (cross_layer_collapse)
  - Exp 2: Vertical SRAM Megablock + Piecewise-Linear Activation (vertical_sram_megablock)
  - Exp 3: Horizontal Super-Matrices + Wide Speculative Tree (wide_tree_supermatrix)

Usage on A100 / H100 (Colab or Linux NVIDIA host):
  python3 scripts/cuda/run_all_colab_evals.py \
      --checkpoint checkpoints/Qwen3.8-27B-original \
      --weights /path/to/model.weights \
      --arch sm_80
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd=None, check=True):
    print(f"[run] {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, file=sys.stderr, end="")
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")
    return res


def detect_gpu():
    res = run(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"],
        check=False,
    )
    if res.returncode != 0:
        return {"name": "unknown", "vram_mib": 0, "arch": "sm_80"}
    line = res.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    cc = parts[2].replace(".", "") if len(parts) > 2 else "80"
    return {"name": parts[0], "vram": parts[1], "arch": f"sm_{cc}"}


def compile_variant(repo_root: Path, checkpoint: str, out_dir: Path, extra_flags: list[str], arch: str):
    cmd = [
        "bun",
        "run",
        "app",
        "compiler",
        "compile",
        "--checkpoint",
        checkpoint,
        "--backend=cuda",
        "--out",
        str(out_dir),
        *extra_flags,
    ]
    run(cmd, cwd=repo_root)
    src = out_dir / "src" / "engine.cu"
    bin_path = out_dir / "bin" / "engine"
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    nvcc_cmd = [
        "nvcc",
        "-O3",
        "-std=c++17",
        f"-arch={arch}",
        "--expt-relaxed-constexpr",
        str(src),
        "-lcublas",
        "-lm",
        "-o",
        str(bin_path),
    ]
    run(nvcc_cmd, cwd=repo_root)
    return bin_path


def main():
    parser = argparse.ArgumentParser(description="Run all 3 CUDA algebraic fronts on A100/H100")
    parser.add_argument("--checkpoint", default="checkpoints/Qwen3.8-27B-original")
    parser.add_argument("--weights", required=True, help="Path to LMW1 model.weights or HF dir")
    parser.add_argument("--arch", default=None, help="CUDA arch (e.g. sm_80 for A100, sm_90 for H100)")
    parser.add_argument("--out-dir", default="/tmp/llm_inner_cuda_eval")
    parser.add_argument("--gen-tokens", type=int, default=128)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    gpu = detect_gpu()
    arch = args.arch or gpu["arch"]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"=== Detected GPU: {gpu} (compiling with -arch={arch}) ===")

    variants = [
        ("baseline", []),
        ("exp1_collapse", ["--collapse", "--collapse-strategy=ridge_ls", "--collapse-max-pairs=4"]),
        ("exp2_megablock", ["--megablock", "--megablock-depth=2", "--pwl-act=pwl_5seg"]),
        ("exp3_wide_tree_b16", ["--wide-tree", "--max-verify-b=16", "--tree-width=4", "--tree-depth=4"]),
        ("exp3_wide_tree_b32", ["--wide-tree", "--max-verify-b=32", "--tree-width=8", "--tree-depth=4"]),
    ]

    summary = {"gpu": gpu, "arch": arch, "variants": {}}
    for name, flags in variants:
        vdir = out_root / name
        bin_path = compile_variant(repo_root, args.checkpoint, vdir, flags, arch)
        prof_json = vdir / "profile.json"
        run(
            [
                str(bin_path),
                "--weights",
                args.weights,
                "--profile",
                "--holdout",
                "--ppl",
                "--gen",
                str(args.gen_tokens),
                "--out-json",
                str(prof_json),
            ],
            cwd=repo_root,
            check=False,
        )
        if prof_json.exists():
            summary["variants"][name] = json.loads(prof_json.read_text())

    for script_name in [
        "eval_exp1_collapse.py",
        "eval_exp2_megablock.py",
        "eval_exp3_wide_tree.py",
    ]:
        script = repo_root / "scripts" / "cuda" / script_name
        if script.exists():
            print(f"\n=== Running {script_name} ===")
            run(
                [
                    sys.executable,
                    str(script),
                    "--checkpoint",
                    args.checkpoint,
                    "--weights",
                    args.weights,
                    "--arch",
                    arch,
                    "--out-json",
                    str(out_root / f"{script.stem}.json"),
                ],
                cwd=repo_root,
                check=False,
            )

    summary_path = out_root / "consolidated_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved consolidated results to {summary_path}")


if __name__ == "__main__":
    main()

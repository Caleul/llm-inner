"""CLI to compile a model checkpoint (Qwen or Llama) into a 100% self-contained Rust artifact for a specific logit.

Usage:
  python helpers/direct_sympy_self_contained_cli.py CHECKPOINT OUTPUT.rs --logit K [--length L] [--workers W] [--memory-mib M]
"""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path
import subprocess
import sys
import time

from direct_sympy_architecture import architecture_plan, prune_plan, last_position_indices
from direct_sympy_parallel import ParallelBudget
from direct_sympy_scalar import compose_scalar_operators
from direct_sympy_scan_backend import install
from direct_sympy_self_contained_rust import (
    write_self_contained_logit_rust,
    emit_self_contained_logit_function,
    prune_scalar_program_for_output,
    verify_zero_function_calls
)
from direct_sympy_strings import StringCompiler, Domain


def main():
    parser = argparse.ArgumentParser(description="Generate a 100% self-contained Rust function for a logit.")
    parser.add_argument("checkpoint", help="Path to model directory (safetensors + config.json)")
    parser.add_argument("output", help="Output path for the .rs artifact")
    parser.add_argument("--logit", type=int, default=0, help="Logit dimension index to compile")
    parser.add_argument("--length", type=int, default=None, help="Specific token sequence length (defaults to all context lengths)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker count")
    parser.add_argument("--memory-mib", type=int, default=4096, help="RAM budget in MiB")
    parser.add_argument("--max-characters", type=int, default=512 * 1024**2, help="Max character budget for CAS")
    parser.add_argument("--validate", action="store_true", help="Compile with rustc and verify zero calls")
    args = parser.parse_args()

    config = json.loads(Path(args.checkpoint, "config.json").read_text())
    width = config["hidden_size"]
    context = config.get("max_position_embeddings", 8)
    vocab = config["vocab_size"]

    if not 0 <= args.logit < vocab:
        raise ValueError(f"Logit index {args.logit} out of range [0, {vocab})")

    lengths = [args.length] if args.length else list(range(1, context + 1))
    print(f"Compiling self-contained logit {args.logit} for lengths: {lengths}")
    started = time.monotonic()

    programs = {}
    certificates = {}
    compiler = StringCompiler(max_characters=args.max_characters)

    for length in lengths:
        print(f"  Composing architecture plan for length {length}...")
        plan = architecture_plan(args.checkpoint, length, max_characters=args.max_characters)
        blocks = prune_plan(plan, last_position_indices(plan))
        domains = {f"X{i+1}": Domain(F(-65504), F(65504), -24, False) for i in range(plan.length * plan.width)}
        with install():
            prog, stats = compose_scalar_operators(
                blocks, compiler, domains, ParallelBudget(args.workers, args.memory_mib * 1024**2),
                max_bytes=args.max_characters
            )
        programs[length] = prog
        certificates[length] = plan.finite_certificate
        print(f"    Length {length}: {len(prog.definitions)} scalar definitions composed.")

    out_path = Path(args.output)
    print(f"Emitting self-contained Rust artifact to {out_path}...")
    if len(lengths) == 1:
        # Single length dedicated function
        length = lengths[0]
        prog = programs[length]
        fn_code = emit_self_contained_logit_function(
            prog, args.logit, input_length=length, input_width=width, fn_name=f"compute_logit_{args.logit}"
        )
        full_code = (
            "// 100% Self-contained compiled logit function.\n"
            f"// Target logit: {args.logit}, Token length: {length}\n"
            "// Dependencies: ZERO (0 helper functions, 0 calls, #![no_std])\n"
            "#![no_std]\n\n"
            f"{fn_code}\n"
        )
        verify_zero_function_calls(full_code, f"compute_logit_{args.logit}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(full_code)
        summary = {
            "path": str(out_path),
            "bytes": len(full_code.encode()),
            "logit": args.logit,
            "length": length,
            "zeroFunctionCalls": True
        }
    else:
        summary = write_self_contained_logit_rust(
            out_path, programs, certificates, logit_index=args.logit, width=width, context=context, max_bytes=args.max_characters
        )

    print(f"Artifact emitted: {summary['bytes']} bytes in {time.monotonic() - started:.2f}s.")
    print("Verification: Zero external functions, Zero helper functions, Zero runtime calls.")

    if args.validate:
        print("Compiling emitted Rust artifact with rustc -C opt-level=3...")
        res = subprocess.run(
            ["rustc", "--crate-type=lib", "--emit=asm", "-C", "opt-level=3", str(out_path), "-o", "-"],
            capture_output=True, text=True, check=True
        )
        asm = res.stdout
        has_call = any(
            line.strip().startswith(("bl ", "blr ", "call ")) for line in asm.splitlines()
        )
        if has_call:
            raise RuntimeError("Validation failed: call instructions detected in compiled assembly!")
        print("Rustc validation passed: Generated machine assembly contains ZERO call instructions!")


if __name__ == "__main__":
    main()

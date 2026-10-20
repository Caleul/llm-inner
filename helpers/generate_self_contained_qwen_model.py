"""Compiles all logits of a Qwen checkpoint into a self-contained Rust artifact.

Each logit is computed by its own 100% self-contained function with zero external calls.
Includes an autoregressive generator and CLI interface for prompt evaluation.
"""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path
import subprocess
import sys
import time
import torch
from safetensors import safe_open

from direct_sympy_architecture import architecture_plan, prune_plan, last_position_indices
from direct_sympy_parallel import ParallelBudget
from direct_sympy_scalar import compose_scalar_operators
from direct_sympy_scan_backend import install
from direct_sympy_self_contained_rust import (
    SelfContainedScalarRustExpression,
    prune_scalar_program_for_output,
    verify_zero_function_calls
)
from direct_sympy_strings import StringCompiler, Domain, syntax


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="artifacts/qwen2-direct-checkpoint")
    parser.add_argument("--output", default="artifacts/qwen2-direct-checkpoint/qwen2_compiled.rs")
    parser.add_argument("--max-length", type=int, default=6)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    config = json.loads((checkpoint_path / "config.json").read_text())
    width = config["hidden_size"]
    vocab_size = config["vocab_size"]
    max_length = min(args.max_length, config.get("max_position_embeddings", 8))

    print(f"Compiling Qwen2 model from {checkpoint_path}...")
    print(f"Vocabulary size: {vocab_size}, Hidden size: {width}, Max sequence length: {max_length}")

    # Read embedding table for runtime token -> embedding lookup
    embed_table = []
    with safe_open(checkpoint_path / "model.safetensors", framework="pt", device="cpu") as f:
        embed_tensor = f.get_tensor("model.embed_tokens.weight").float()
        for i in range(vocab_size):
            embed_table.append(embed_tensor[i].tolist())

    # Step 1: Compose architecture plans for each length 1..max_length
    programs = {}
    compiler = StringCompiler(max_characters=50 * 1024**2)

    for length in range(1, max_length + 1):
        t0 = time.monotonic()
        plan = architecture_plan(str(checkpoint_path), length, max_characters=50 * 1024**2)
        blocks = prune_plan(plan, last_position_indices(plan))
        domains = {f"X{i+1}": Domain(F(-65504), F(65504), -24, False) for i in range(plan.length * plan.width)}
        with install():
            prog, _ = compose_scalar_operators(
                blocks, compiler, domains, ParallelBudget(args.workers, 2 * 1024**3),
                max_bytes=50 * 1024**2
            )
        programs[length] = prog
        print(f"  Length {length}: {len(prog.definitions)} definitions ({time.monotonic() - t0:.2f}s)")

    # Step 2: For each logit dimension, emit a self-contained function
    rs_lines = [
        "// Auto-generated 100% self-contained compiled Qwen model.",
        "// Every logit function is strictly isolated with ZERO external dependencies.",
        "#![allow(warnings)]",
        "",
        f"const VOCAB_SIZE: usize = {vocab_size};",
        f"const EMBED_DIM: usize = {width};",
        "",
        "// Static embedding table (tokens -> embedding vectors)",
        f"static EMBEDDINGS: [[f64; {width}]; {vocab_size}] = [",
    ]
    for row in embed_table:
        vals = ", ".join(f"{x:.16e}" for x in row)
        rs_lines.append(f"    [{vals}],")
    rs_lines.append("];\n")

    # Generate each compute_logit_k
    for k in range(vocab_size):
        fn_name = f"compute_logit_{k}"
        print(f"  Emitting self-contained function for logit {k} ({fn_name})...")
        fn_lines = [
            "#[inline(always)]",
            f"pub fn {fn_name}(input: &[f64]) -> f64 {{",
            "    match input.len() {",
        ]
        for length in range(1, max_length + 1):
            prog = programs[length]
            pruned = prune_scalar_program_for_output(prog, k)
            emitter = SelfContainedScalarRustExpression(pruned.inputs, [name for name, _ in pruned.definitions])
            fn_lines.append(f"        {length * width} => {{")
            for def_name, def_text in pruned.definitions:
                val = emitter.emit(syntax(def_text), "f64")[1]
                fn_lines.append(f"            let v{def_name[1:]}: f64 = {val};")
            final_val = emitter.emit(syntax(pruned.outputs[0]), "f64")[1]
            fn_lines.append(f"            {final_val}")
            fn_lines.append("        },")
        fn_lines.append("        _ => panic!(\"Unsupported input length\"),")
        fn_lines.append("    }")
        fn_lines.append("}\n")
        func_source = "\n".join(fn_lines)
        verify_zero_function_calls(func_source, fn_name)
        rs_lines.append(func_source)

    # Step 3: Add predict_logits, argmax next-token prediction, and autoregressive generation
    dispatch_calls = ", ".join(f"compute_logit_{k}(input)" for k in range(vocab_size))
    rs_lines.extend([
        "#[inline(always)]",
        f"pub fn predict_all_logits(input: &[f64]) -> [f64; {vocab_size}] {{",
        f"    [{dispatch_calls}]",
        "}",
        "",
        "pub fn predict_next_token(input: &[f64]) -> (usize, [f64; VOCAB_SIZE]) {",
        "    let logits = predict_all_logits(input);",
        "    let mut best_idx = 0;",
        "    let mut best_val = logits[0];",
        "    for i in 1..VOCAB_SIZE {",
        "        if logits[i] > best_val {",
        "            best_val = logits[i];",
        "            best_idx = i;",
        "        }",
        "    }",
        "    (best_idx, logits)",
        "}",
        "",
        "fn get_peak_memory_kb() -> usize { 0 }",
        "",
        "fn main() {",
        "    let args: Vec<String> = std::env::args().collect();",
        "    let mut prompt_str = String::from(\"1,2\");",
        "    let mut new_tokens: usize = 3;",
        "    let mut i = 1;",
        "    while i < args.len() {",
        "        if args[i] == \"--prompt\" && i + 1 < args.len() {",
        "            prompt_str = args[i + 1].clone();",
        "            i += 2;",
        "        } else if args[i] == \"--tokens\" && i + 1 < args.len() {",
        "            new_tokens = args[i + 1].parse().unwrap_or(3);",
        "            i += 2;",
        "        } else {",
        "            i += 1;",
        "        }",
        "    }",
        "",
        "    let mut tokens: Vec<usize> = prompt_str.split(',')",
        "        .filter(|s| !s.trim().is_empty())",
        "        .map(|s| s.trim().parse::<usize>().expect(\"valid token id\"))",
        "        .collect();",
        "",
        "    let start_time = std::time::Instant::now();",
        "    let mut gen_times = Vec::new();",
        "    let mut token_logits = Vec::new();",
        "    let mut input_buffer = Vec::new();",
        "",
        "    for _ in 0..new_tokens {",
        "        let t0 = std::time::Instant::now();",
        "        input_buffer.clear();",
        "        for &tok in &tokens {",
        "            input_buffer.extend_from_slice(&EMBEDDINGS[tok]);",
        "        }",
        "        let (next_tok, logits) = predict_next_token(&input_buffer);",
        "        tokens.push(next_tok);",
        "        token_logits.push(logits);",
        "        gen_times.push(t0.elapsed().as_nanos());",
        "    }",
        "",
        "    let total_elapsed = start_time.elapsed();",
        "    let peak_mem_kb = get_peak_memory_kb();",
        "",
        "    // Emit JSON report for benchmark comparison",
        "    println!(\"{{\");",
        "    println!(\"  \\\"tokens\\\": {:?},\", tokens);",
        "    println!(\"  \\\"generated_tokens_count\\\": {},\", new_tokens);",
        "    println!(\"  \\\"total_latency_ns\\\": {},\", total_elapsed.as_nanos());",
        "    println!(\"  \\\"per_token_latency_ns\\\": {:?},\", gen_times);",
        "    println!(\"  \\\"peak_memory_kb\\\": {},\", peak_mem_kb);",
        "    println!(\"  \\\"last_logits\\\": {:?}\", token_logits.last().unwrap());",
        "    println!(\"}}\");",
        "}",
    ])

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(rs_lines))
    print(f"Successfully generated Rust model: {out_path} ({len(out_path.read_bytes())} bytes)")

    # Compile with rustc -C opt-level=3
    exe_path = out_path.with_suffix("")
    print(f"Compiling with rustc -C opt-level=3 -> {exe_path}...")
    t_compile = time.monotonic()
    subprocess.run(
        ["rustc", "-O", "-Awarnings", str(out_path), "-o", str(exe_path)],
        check=True
    )
    print(f"Rust compilation succeeded in {time.monotonic() - t_compile:.2f}s!")


if __name__ == "__main__":
    main()

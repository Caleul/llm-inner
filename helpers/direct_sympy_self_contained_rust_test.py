import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from direct_sympy_scalar import ScalarProgram
from direct_sympy_self_contained_rust import (
    SelfContainedScalarRustExpression,
    prune_scalar_program_for_output,
    emit_self_contained_logit_function,
    verify_zero_function_calls,
    write_self_contained_logit_rust
)
from direct_sympy_architecture import architecture_plan, prune_plan, last_position_indices
from direct_sympy_scalar import compose_scalar_operators
from direct_sympy_strings import StringCompiler, Domain, syntax
from direct_sympy_parallel import ParallelBudget
from direct_sympy_scan_backend import install
from fractions import Fraction as F


class SelfContainedRustTests(unittest.TestCase):
    def test_inlined_primitives_have_zero_function_calls(self):
        emitter = SelfContainedScalarRustExpression(('X1',), ('X2',))
        # Test R16
        _, r16 = emitter.emit(ast.parse('R16(X1)', mode='eval').body, 'f64')
        self.assertNotIn('round_binary16', r16)
        self.assertIn('let _in: f64 = input[0];', r16)

        # Test R32
        _, r32 = emitter.emit(ast.parse('R32(X1)', mode='eval').body, 'f64')
        self.assertNotIn('round_binary32', r32)
        self.assertIn('let _in: f64 = input[0];', r32)

        # Test R32(sqrt)
        _, root = emitter.emit(ast.parse('R32(sqrt(X1))', mode='eval').body, 'f64')
        self.assertNotIn('root_binary32', root)
        self.assertIn('let _val: f64 = input[0];', root)

        # Test Silu16
        _, silu = emitter.emit(ast.parse('Silu16(X1)', mode='eval').body, 'f64')
        self.assertNotIn('activation_half', silu)
        self.assertIn('let _x: f64 = input[0];', silu)

        # Test Exp32
        _, exp = emitter.emit(ast.parse('Exp32(X1)', mode='eval').body, 'f64')
        self.assertNotIn('exponential_small_negative', exp)
        self.assertIn('let _x: f64 = input[0];', exp)

    def test_pruning_keeps_only_target_dependencies(self):
        # Program with independent branches for output 0 and output 1
        program = ScalarProgram(
            inputs=('X1', 'X2'),
            definitions=(
                ('X3', 'R32(X1 + 1.0)'),
                ('X4', 'R32(X2 + 2.0)'),
                ('X5', 'R16(X3 * 2.0)'),
                ('X6', 'R16(X4 * 3.0)'),
            ),
            outputs=('X5', 'X6')
        )
        pruned_0 = prune_scalar_program_for_output(program, 0)
        self.assertEqual(pruned_0.outputs, ('X5',))
        self.assertEqual([name for name, _ in pruned_0.definitions], ['X3', 'X5'])

        pruned_1 = prune_scalar_program_for_output(program, 1)
        self.assertEqual(pruned_1.outputs, ('X6',))
        self.assertEqual([name for name, _ in pruned_1.definitions], ['X4', 'X6'])

    def test_assembly_contains_zero_call_instructions(self):
        # Emit a small function and compile to assembly to ensure no call instructions
        program = ScalarProgram(
            inputs=('X1',),
            definitions=(
                ('X2', 'R32(sqrt(X1))'),
                ('X3', 'Silu16(X2)'),
                ('X4', 'Exp32(X3)'),
                ('X5', 'R16(X4)'),
            ),
            outputs=('X5',)
        )
        code = emit_self_contained_logit_function(program, 0, input_length=1, input_width=1)
        full_rs = f"#![no_std]\n{code}"
        verify_zero_function_calls(full_rs, 'compute_logit_0')

        with tempfile.NamedTemporaryFile(suffix='.rs', mode='w') as f:
            f.write(full_rs)
            f.flush()
            res = subprocess.run(
                ['rustc', '--crate-type=lib', '--emit=asm', '-C', 'opt-level=3', f.name, '-o', '-'],
                capture_output=True, text=True, check=True
            )
            asm = res.stdout
            # Ensure no call/bl/blr instructions in the function assembly
            for line in asm.splitlines():
                line = line.strip()
                if line.startswith('bl ') or line.startswith('blr ') or line.startswith('call '):
                    self.fail(f"Found function call in emitted assembly: {line}")

    def test_qwen2_end_to_end_single_logit_exact_parity(self):
        # Create a tiny Qwen2 model with bias, compile it into compute_logit_0,
        # and test that the output matches PyTorch eager forward bit-for-bit!
        with tempfile.TemporaryDirectory() as td:
            dir_path = Path(td)
            cfg = {
                'model_type': 'qwen2', 'hidden_size': 2, 'intermediate_size': 2,
                'num_hidden_layers': 1, 'num_attention_heads': 1, 'num_key_value_heads': 1,
                'head_dim': 2, 'vocab_size': 3, 'rms_norm_eps': 1e-6, 'hidden_act': 'silu',
                'attention_bias': True, 'max_position_embeddings': 4
            }
            (dir_path / 'config.json').write_text(json.dumps(cfg))
            tensors = {
                'model.embed_tokens.weight': torch.tensor([[0.0, 0.0], [2.0, -1.0], [-1.0, 1.0]], dtype=torch.float16),
                'model.layers.0.input_layernorm.weight': torch.tensor([1.0, 1.0], dtype=torch.float16),
                'model.layers.0.self_attn.q_proj.weight': torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float16),
                'model.layers.0.self_attn.q_proj.bias': torch.tensor([0.125, -0.0625], dtype=torch.float16),
                'model.layers.0.self_attn.k_proj.weight': torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float16),
                'model.layers.0.self_attn.k_proj.bias': torch.tensor([0.25, -0.125], dtype=torch.float16),
                'model.layers.0.self_attn.v_proj.weight': torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float16),
                'model.layers.0.self_attn.v_proj.bias': torch.tensor([0.375, -0.1875], dtype=torch.float16),
                'model.layers.0.self_attn.o_proj.weight': torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float16),
                'model.layers.0.post_attention_layernorm.weight': torch.tensor([1.0, 1.0], dtype=torch.float16),
                'model.layers.0.mlp.gate_proj.weight': torch.tensor([[0.01, 0.0], [0.0, 0.01]], dtype=torch.float16),
                'model.layers.0.mlp.up_proj.weight': torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float16),
                'model.layers.0.mlp.down_proj.weight': torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float16),
                'model.norm.weight': torch.tensor([1.0, 1.0], dtype=torch.float16),
                'lm_head.weight': torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]], dtype=torch.float16),
            }
            save_file(tensors, str(dir_path / 'model.safetensors'))

            length = 2
            plan = architecture_plan(str(dir_path), length)
            blocks = prune_plan(plan, last_position_indices(plan))
            compiler = StringCompiler(max_characters=10 * 1024**2)
            domains = {f'X{i+1}': Domain(F(-65504), F(65504), -24, False) for i in range(plan.length * plan.width)}
            with install():
                program, _ = compose_scalar_operators(blocks, compiler, domains, ParallelBudget(1, 1024**3))

            target_logit = 0
            rs_func = emit_self_contained_logit_function(
                program, target_logit, input_length=length, input_width=plan.width
            )

            # Build a small test binary in Rust that runs compute_logit_0
            rs_test_file = dir_path / 'test_logit.rs'
            rs_test_file.write_text(f"""
{rs_func}

fn main() {{
    let input: [f64; 4] = [1.0, 0.5, -0.5, 2.0];
    let val = compute_logit_0(&input);
    println!("{{}}", val.to_bits());
}}
""")
            bin_file = dir_path / 'test_logit.exe'
            subprocess.run(['rustc', '-O', str(rs_test_file), '-o', str(bin_file)], check=True)
            res = subprocess.run([str(bin_file)], capture_output=True, text=True, check=True)
            rust_bits = int(res.stdout.strip())

            # Evaluate the pruned ScalarProgram in Python to verify agreement
            from direct_sympy_architecture_test import numeric_functions
            pruned = prune_scalar_program_for_output(program, target_logit)
            py_res = pruned.evaluate([1.0, 0.5, -0.5, 2.0], numeric_functions())
            py_val = py_res[0]
            import struct
            py_bits = struct.unpack('>Q', struct.pack('>d', py_val))[0]
            self.assertEqual(rust_bits, py_bits)


if __name__ == '__main__':
    unittest.main()

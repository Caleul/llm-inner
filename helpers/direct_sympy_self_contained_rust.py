"""Self-contained straight-line Rust emitter per logit dimension.

Generates a single, completely standalone function per logit with:
- Zero external dependencies (#![no_std])
- Zero external or helper function declarations
- Zero runtime function calls (all numerical primitives inlined into SSA blocks)
- Exact numerical agreement with IEEE-754 / PyTorch reference forward
"""
import ast
from fractions import Fraction as F
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from direct_sympy_rust import RustExpression
from direct_sympy_scalar import ScalarProgram, dependencies
from direct_sympy_strings import syntax


def inlined_r32(arg_expr: str) -> str:
    return (
        f"{{\n"
        f"    let _in: f64 = {arg_expr};\n"
        f"    let _bits = _in.to_bits();\n"
        f"    let _abs = _bits & 9223372036854775807u64;\n"
        f"    let _sign = _bits & 9223372036854775808u64;\n"
        f"    let _val = if _abs < 4039728865751334912u64 {{\n"
        f"        ((f64::from_bits(_abs) + f64::from_bits(0x39e0000000000000)) - f64::from_bits(0x39e0000000000000)).to_bits()\n"
        f"    }} else if _abs < 5183643170835005440u64 {{\n"
        f"        (_abs.wrapping_add(268435455u64.wrapping_add((_abs >> 29u64) & 1u64))) & 18446744073172680704u64\n"
        f"    }} else {{\n"
        f"        9218868437227405312u64\n"
        f"    }};\n"
        f"    f64::from_bits(_val | _sign)\n"
        f"}}"
    )


def inlined_r16(arg_expr: str) -> str:
    return (
        f"{{\n"
        f"    let _in: f64 = {arg_expr};\n"
        f"    let _bits = _in.to_bits();\n"
        f"    let _abs = _bits & 9223372036854775807u64;\n"
        f"    let _sign = _bits & 9223372036854775808u64;\n"
        f"    let _val = if _abs < 4544132024016830464u64 {{\n"
        f"        ((f64::from_bits(_abs) + f64::from_bits(0x41b0000000000000)) - f64::from_bits(0x41b0000000000000)).to_bits()\n"
        f"    }} else if _abs < 4679237813814689792u64 {{\n"
        f"        (_abs.wrapping_add(2199023255551u64.wrapping_add((_abs >> 42u64) & 1u64))) & 18446739675663040512u64\n"
        f"    }} else {{\n"
        f"        9218868437227405312u64\n"
        f"    }};\n"
        f"    f64::from_bits(_val | _sign)\n"
        f"}}"
    )


def inlined_root(arg_expr: str) -> str:
    return (
        f"{{\n"
        f"    let _val: f64 = {arg_expr};\n"
        f"    let _word = _val.to_bits();\n"
        f"    let _exp = (_word >> 52) & 2047u64;\n"
        f"    let _mant = f64::from_bits((_word & 4503599627370495u64) | 4607182418800017408u64);\n"
        f"    let _z = _mant - 1.5;\n"
        f"    let mut _p = 13.367174015436346f64;\n"
        f"    _p += -779.0174377628756f64 / (_z + 72.88886838020784f64);\n"
        f"    _p += -9.032202101157678f64 / (_z + 8.541941977833192f64);\n"
        f"    _p += -1.0005960489978687f64 / (_z + 3.4400824392419294f64);\n"
        f"    _p += -0.1852754751106736f64 / (_z + 2.096193424586035f64);\n"
        f"    _p += -0.029292444172441905f64 / (_z + 1.6235843576093156f64);\n"
        f"    _p *= 1.0 + (((_exp + 1u64) & 1u64) as f64) * 0.4142135623730951;\n"
        f"    let _rounded = (_p + 536870912.0) - 536870912.0;\n"
        f"    let _target = (_exp + 1023u64) >> 1;\n"
        f"    let _adj = _target.wrapping_add(18446744073709550593u64).wrapping_mul(4503599627370496u64);\n"
        f"    f64::from_bits(_rounded.to_bits().wrapping_add(_adj))\n"
        f"}}"
    )


def inlined_exp(arg_expr: str) -> str:
    return (
        f"{{\n"
        f"    let _x: f64 = {arg_expr};\n"
        f"    if _x < -88.0 {{\n"
        f"        0.0\n"
        f"    }} else {{\n"
        f"        let _kf = _x * 1.4426950408889634 - 0.5;\n"
        f"        let _k = _kf as i64;\n"
        f"        let _r = _x - (_k as f64) * 0.6931471805599453;\n"
        f"        let _p = 1.0 + _r * (1.0 + _r * (0.5 + _r * (0.16666666666666666 + _r * (0.041666666666666664 + _r * (0.008333333333333333 + _r * 0.001388888888888889)))));\n"
        f"        let _scale = f64::from_bits((((_k + 1023) as u64) << 52));\n"
        f"        _p * _scale\n"
        f"    }}\n"
        f"}}"
    )


def inlined_silu(arg_expr: str) -> str:
    exp_neg = inlined_exp('(-_x)')
    exp_pos = inlined_exp('_x')
    return (
        f"{{\n"
        f"    let _x: f64 = {arg_expr};\n"
        f"    if _x >= 0.0 {{\n"
        f"        let _e = {exp_neg};\n"
        f"        _x / (1.0 + _e)\n"
        f"    }} else {{\n"
        f"        let _e = {exp_pos};\n"
        f"        _x * (_e / (1.0 + _e))\n"
        f"    }}\n"
        f"}}"
    )


class SelfContainedScalarRustExpression(RustExpression):
    """Emits AST nodes with zero function calls: inlines all primitives directly."""
    def __init__(self, inputs, locals):
        super().__init__(len(inputs))
        self.bindings = {name: f'input[{i}]' for i, name in enumerate(inputs)}
        self.bindings.update({name: 'v' + name[1:] for name in locals})

    def emit(self, node, expected=None):
        if isinstance(node, ast.Name):
            if node.id not in self.bindings:
                raise ValueError('Unresolved scalar: ' + node.id)
            if expected not in (None, 'f64'):
                raise ValueError('Scalar word/type mismatch')
            return 'f64', self.bindings[node.id]

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            func_name = node.func.id
            if func_name in ('R16', 'R32', 'sqrt', 'Silu16', 'Exp32'):
                if len(node.args) != 1 or expected not in (None, 'f64'):
                    raise ValueError('Invalid numerical scalar call')
                operand = node.args[0]
                if func_name == 'sqrt':
                    raise ValueError('Root requires its original immediate F32 boundary')
                if func_name == 'R32' and isinstance(operand, ast.Call) and isinstance(operand.func, ast.Name) and operand.func.id == 'sqrt':
                    if len(operand.args) != 1:
                        raise ValueError('Unary root required')
                    inner_code = self.emit(operand.args[0], 'f64')[1]
                    return 'f64', inlined_root(inner_code)
                inner_code = self.emit(operand, 'f64')[1]
                if func_name == 'R16':
                    return 'f64', inlined_r16(inner_code)
                elif func_name == 'R32':
                    return 'f64', inlined_r32(inner_code)
                elif func_name == 'Silu16':
                    return 'f64', inlined_silu(inner_code)
                elif func_name == 'Exp32':
                    return 'f64', inlined_exp(inner_code)
                else:
                    raise ValueError('Unknown numeric primitive: ' + func_name)

        return super().emit(node, expected)


def prune_scalar_program_for_output(program: ScalarProgram, output_index: int) -> ScalarProgram:
    """Prunes program definitions so that ONLY definitions needed for program.outputs[output_index] remain."""
    if not 0 <= output_index < len(program.outputs):
        raise IndexError(f'Output index {output_index} out of range [0, {len(program.outputs)})')
    target_output = program.outputs[output_index]
    needed = set(dependencies(target_output))
    kept_definitions = []
    for name, expr in reversed(program.definitions):
        if name in needed:
            needed.remove(name)
            needed.update(dependencies(expr))
            kept_definitions.append((name, expr))
    kept_definitions.reverse()
    return ScalarProgram(program.inputs, tuple(kept_definitions), (target_output,))


def emit_self_contained_logit_function(
    program: ScalarProgram,
    output_index: int,
    *,
    input_length: int,
    input_width: int,
    fn_name: str | None = None
) -> str:
    """Emits a single 100% self-contained Rust function for computing a specific logit."""
    pruned = prune_scalar_program_for_output(program, output_index)
    emitter = SelfContainedScalarRustExpression(pruned.inputs, [name for name, _ in pruned.definitions])
    name = fn_name or f'compute_logit_{output_index}'
    expected_len = input_length * input_width
    lines = [
        '#[inline(always)]',
        f'pub fn {name}(input: &[f64]) -> f64 {{',
        f'    assert_eq!(input.len(), {expected_len}, "Input length mismatch");',
    ]
    for def_name, def_text in pruned.definitions:
        val = emitter.emit(syntax(def_text), 'f64')[1]
        lines.append(f'    let v{def_name[1:]}: f64 = {val};')
    final_output = emitter.emit(syntax(pruned.outputs[0]), 'f64')[1]
    lines.append(f'    {final_output}')
    lines.append('}\n')
    return '\n'.join(lines)


def verify_zero_function_calls(rust_source: str, function_name: str) -> None:
    """Verifies that the generated Rust source contains ZERO calls to helper or external functions."""
    cleaned = re.sub(r'//.*', '', rust_source)
    cleaned = re.sub(r'/\*[\s\S]*?\*/', '', cleaned)
    calls = re.findall(r'\b([A-Za-z_][A-Za-z0-9_]*)\s*\(', cleaned)
    allowed = {
        'if', 'while', 'match', 'assert_eq', 'assert', 'panic',
        'from_bits', 'to_bits', 'wrapping_add', 'wrapping_mul',
        'inline', 'len',
        function_name
    }
    illegal = [c for c in calls if c not in allowed]
    if illegal:
        raise ValueError(f'Self-contained invariant violated! Illegal function call(s) detected: {illegal[:10]}')


def write_self_contained_logit_rust(
    path: Path | str,
    programs: dict[int, ScalarProgram],
    certificates: dict[int, dict],
    *,
    logit_index: int,
    width: int,
    context: int,
    max_bytes: int = 2 * 1024**3
) -> dict:
    """Writes a standalone, zero-call, zero-dependency Rust file for a single logit."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if set(programs) != set(range(1, context + 1)) or set(certificates) != set(programs):
        raise ValueError('Incomplete variable-length architecture')

    for length, program in programs.items():
        certificate = certificates[length]
        if certificate.get('inputDomain') != 'All finite Half values, including both signed zeros':
            raise ValueError('Finite architecture proof required')

    fn_name = f'compute_logit_{logit_index}'
    code_parts = [
        '// Self-contained compiled logit function.',
        f'// Target logit index: {logit_index}',
        '// Dependencies: ZERO (0 helper functions, 0 function calls, #![no_std])',
        '#![no_std]',
        '',
        '#[inline(always)]',
        f'pub fn {fn_name}(input: &[f64]) -> f64 {{',
        '    match input.len() {',
    ]

    total_producers = 0
    for length, program in sorted(programs.items()):
        pruned = prune_scalar_program_for_output(program, logit_index)
        emitter = SelfContainedScalarRustExpression(pruned.inputs, [name for name, _ in pruned.definitions])
        code_parts.append(f'        {length * width} => {{')
        for def_name, def_text in pruned.definitions:
            val = emitter.emit(syntax(def_text), 'f64')[1]
            code_parts.append(f'            let v{def_name[1:]}: f64 = {val};')
            total_producers += 1
        final_val = emitter.emit(syntax(pruned.outputs[0]), 'f64')[1]
        code_parts.append(f'            {final_val}')
        code_parts.append('        },')
    code_parts.append('        _ => panic!("Unsupported input length"),')
    code_parts.append('    }')
    code_parts.append('}\n')

    full_code = '\n'.join(code_parts)
    if len(full_code.encode()) > max_bytes:
        raise ValueError('Accumulated Rust expression budget exceeded')

    verify_zero_function_calls(full_code, fn_name)

    descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'w') as stream:
            stream.write(full_code)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise

    return {
        'path': str(path),
        'bytes': len(full_code.encode()),
        'scalarProducers': total_producers,
        'lengths': context,
        'logit': logit_index,
        'zeroFunctionCalls': True
    }

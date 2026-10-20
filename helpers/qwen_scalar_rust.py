"""Emit Qwen scalar candidates through the existing direct Rust expression path.

Finite conversion bodies are shared with the proved compiler. This emitter
does not certify the whole-model nonfinite paths or complete architecture.
"""
import ast
from fractions import Fraction as F
from pathlib import Path
import sys

from direct_sympy_conversions import FiniteSource, lower_finite_conversion
from direct_sympy_rust import emit_scalar
from direct_sympy_scalar_rust import ScalarRustExpression
from direct_sympy_strings import Domain, StringCompiler, syntax


def rms_root_body():
    """Existing certified positive-normal F32 root, with an infinity arm.

    RMS variance includes positive normal epsilon; subnormal/negative/NaN
    variance needs a different certificate and is not admitted by this body.
    """
    from direct_sympy_sqrt import CONSTANT_TERM, PARTIAL_FRACTIONS
    lines = ['fn rms_root(value:f32)->f32 {', 'let value=value as f64;',
             'if value==f64::INFINITY {return f32::INFINITY;}',
             'let word=value.to_bits();let exponent=(word>>52)&2047u64;',
             'let mantissa=f64::from_bits((word&4503599627370495u64)|4607182418800017408u64);',
             'let z=mantissa-1.5;', f'let p={CONSTANT_TERM!r}f64;']
    for residue, pole in PARTIAL_FRACTIONS:
        lines.append(f'let p=p+({residue!r}f64/(z+{pole!r}f64));')
    lines += ['let p=p*(1.0+(((exponent+1u64)&1u64) as f64)*0.4142135623730951);',
              'let rounded=(p+536870912.0)-536870912.0;',
              'let target=(exponent+1023u64)>>1;',
              'let adjustment=target.wrapping_add(18446744073709550593u64).wrapping_mul(4503599627370496u64);',
              'f64::from_bits(rounded.to_bits().wrapping_add(adjustment)) as f32', '}']
    return '\n'.join(lines)


def rms_inverse_root_body():
    """Reciprocal of the unrounded root, refined before its F32 boundary."""
    from direct_sympy_sqrt import CONSTANT_TERM, PARTIAL_FRACTIONS
    lines=['fn rms_inverse_root(value:f32)->f32 {',
           'if value.to_bits()&0x7fffffff>0x7f800000 {return f32::from_bits(0x7fc00000);}',
           'if value==f32::INFINITY {return 0.0;}',
           'let value=value as f64;let word=value.to_bits();let exponent=(word>>52)&2047u64;',
           'let mantissa=f64::from_bits((word&4503599627370495u64)|4607182418800017408u64);',
           'let odd=(exponent+1u64)&1u64;let n=mantissa*(1.0+odd as f64);',
           'let z=mantissa-1.5;',f'let p={CONSTANT_TERM!r}f64;']
    for residue,pole in PARTIAL_FRACTIONS:
        lines.append(f'let p=p+({residue!r}f64/(z+{pole!r}f64));')
    lines+=['let p=p*(1.0+(odd as f64)*0.4142135623730951);',
            'let p=0.5*(p+n/p);let reciprocal=1.0/p;',
            'let shift=((exponent as i64)-1023).div_euclid(2);',
            'let scaled=reciprocal.to_bits().wrapping_sub((shift as u64).wrapping_mul(4503599627370496u64));',
            'let rounded=scaled.wrapping_add(268435455u64+((scaled>>29)&1u64))&18446744073172680704u64;',
            'f64::from_bits(rounded) as f32','}']
    return '\n'.join(lines)


class QwenScalarExpression(ScalarRustExpression):
    def emit(self, node, expected=None):
        if isinstance(node, ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub,ast.Mult,ast.Div)) and expected in (None,'f64'):
            # Preserve the AST's exact association; remove only delimiters
            # made unnecessary by Rust precedence and left associativity.
            precedence=lambda op: 2 if isinstance(op,(ast.Mult,ast.Div)) else 1
            level=precedence(node.op)
            def operand(child,right):
                text=self.emit(child,'f64')[1]
                if isinstance(child,ast.BinOp) and isinstance(child.op,(ast.Add,ast.Sub,ast.Mult,ast.Div)):
                    child_level=precedence(child.op)
                    if child_level<level or (right and child_level==level):
                        text='('+text+')'
                return text
            operator={ast.Add:'+',ast.Sub:'-',ast.Mult:'*',ast.Div:'/'}[type(node.op)]
            return 'f64',operand(node.left,False)+' '+operator+' '+operand(node.right,True)

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'FMA32':
            if len(node.args)!=3 or expected not in (None,'f64'):
                raise ValueError('Invalid F32 fused multiply-add boundary')
            a,b,c=[self.emit(value,'f64')[1] for value in node.args]
            return 'f64','((('+a+') as f32).mul_add(('+b+') as f32,('+c+') as f32) as f64)'

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ('SiluBF16','SigmoidBF16','SoftplusBF16'):
            if len(node.args)!=1 or expected not in (None,'f64'):
                raise ValueError('Invalid BF16 SiLU boundary')
            function={'SiluBF16':'qwen_silu_bf16','SigmoidBF16':'qwen_sigmoid_bf16','SoftplusBF16':'qwen_softplus_bf16'}[node.func.id]
            return 'f64','('+function+'(('+self.emit(node.args[0],'f64')[1]+') as f32) as f64)'

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'RMSRSqrt32':
            if len(node.args)!=1 or expected not in (None,'f64'):
                raise ValueError('Invalid inverse RMS root boundary')
            return 'f64','(rms_inverse_root(('+self.emit(node.args[0],'f64')[1]+') as f32) as f64)'
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'RMSRoot32':
            if len(node.args) != 1 or expected not in (None, 'f64'):
                raise ValueError('Invalid RMS root boundary')
            return 'f64', '(rms_root((' + self.emit(node.args[0], 'f64')[1] + ') as f32) as f64)'
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'RBF16':
            if len(node.args) != 1 or expected not in (None, 'f64'):
                raise ValueError('Invalid BF16 scalar boundary')
            return 'f64', 'round_bfloat16_finite(' + self.emit(node.args[0], 'f64')[1] + ')'
        return super().emit(node, expected)


def write_candidate(path, program):
    program.validate()
    domain = {'X1': Domain(-F(sys.float_info.max), F(sys.float_info.max), -1074, False)}
    compiler = StringCompiler()
    # These are finite-source kernels. Complete Qwen admission also needs
    # native-compatible propagation of any infinities/NaNs produced upstream.
    bodies = []
    if any('SiluBF16(' in text or 'SigmoidBF16(' in text or 'SoftplusBF16(' in text for _,text in program.definitions):
        from qwen_silu_scalar import silu_body
        bodies.append(silu_body())
        from qwen_softplus_scalar import softplus_body
        bodies.append(softplus_body())
    if any('RMSRoot32(' in text for _,text in program.definitions):
        bodies.append(rms_root_body())
    if any('RMSRSqrt32(' in text for _,text in program.definitions):
        bodies.append(rms_inverse_root_body())
    for kind, name in [('R32', 'round_binary32'), ('RBF16', 'round_bfloat16_finite')]:
        expression = lower_finite_conversion('X1', kind,
            FiniteSource(-sys.float_info.max, sys.float_info.max), compiler, domain)
        bodies.append(f'#[inline(never)]\nfn {name}(value:f64)->f64 {{ let input=[value]; ' + emit_scalar(expression, 1) + ' }')
    emitter = QwenScalarExpression(program.inputs, [name for name, _ in program.definitions])
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    try:
        with temporary.open('w') as stream:
            stream.write('#![allow(unused_parens, unused_variables)]\n')
            stream.write('\n'.join(bodies) + '\n')
            stream.write(f'pub fn predict(input:&[f64])->[f64;{len(program.outputs)}] {{\n')
            stream.write(f'assert_eq!(input.len(),{len(program.inputs)});\n')
            for name, expression in program.definitions:
                stream.write('let v' + name[1:] + ':f64=' + emitter.emit(syntax(expression), 'f64')[1] + ';\n')
            stream.write('[' + ','.join(emitter.emit(syntax(text), 'f64')[1] for text in program.outputs) + ']\n}\n')
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return {'bytes': path.stat().st_size, 'producers': len(program.definitions),
            'outputs': len(program.outputs), 'finalArtifactParity': False,
            'admitted': False, 'unverified': ['Complete architecture', 'Native nonfinite paths', 'Full-domain evaluation ordering']}

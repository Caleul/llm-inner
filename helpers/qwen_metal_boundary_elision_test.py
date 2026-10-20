"""Certified-boundary simplification, including nonfinite and signed-zero inputs."""
import ast
import subprocess
import tempfile
import unittest
from pathlib import Path
from qwen_metal_scalar_expression import MetalQMVExpression, METAL_QMV_MATH
from qwen_inline_math import MathInliner


class BoundaryElisionTests(unittest.TestCase):
    def test_only_certified_names_elide_operand_boundary(self):
        emitter = MetalQMVExpression(['X1'], ['X2'], normal_f32_names=['X2'])
        self.assertFalse(emitter.normal_f32(ast.parse('X1', mode='eval').body))
        self.assertTrue(emitter.normal_f32(ast.parse('X2', mode='eval').body))
        self.assertFalse(emitter.normal_f32(ast.parse('RBF16(X1)', mode='eval').body))
        self.assertFalse(emitter.normal_f32(ast.parse('1e-40', mode='eval').body))

    def test_boundaries_preserve_words_for_full_bf16_and_random_f32(self):
        emitter = MetalQMVExpression([], ['X1', 'X2'], normal_f32_names=['X1', 'X2'])
        expressions = ['R32(X1 + X2)', 'R32(X1 * X2)', 'R32(X1 / X2)',
                       'R32(X1 - X2)', 'FMA32(X1,X2,X1)', 'R32(X1)']
        original = MetalQMVExpression([], ['X1', 'X2'])
        inliner = MathInliner(METAL_QMV_MATH)
        body = ''
        for expression in expressions:
            node = ast.parse(expression, mode='eval').body
            expected = original.emit(node, 'f64')[1]
            actual = inliner.expression(emitter.emit(node, 'f64')[1])
            body += f'assert_eq!(({expected}).to_bits(),({actual}).to_bits());'
        source = METAL_QMV_MATH + '''
fn main(){let mut seed=38u32;for index in 0..265536u32{
let word=if index<65536{index<<16}else{seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);seed};
let v1=metal_f32(f32::from_bits(word)) as f64;
let v2=metal_f32(f32::from_bits(word.rotate_left(17))) as f64;
''' + body + '}}'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'boundary.rs'; path.write_text(source)
            binary = path.with_suffix('')
            subprocess.run(['rustc', '--edition=2021', '--cap-lints', 'allow', '-O',
                            str(path), '-o', str(binary)], check=True, capture_output=True)
            subprocess.run([str(binary)], check=True)


if __name__ == '__main__': unittest.main()

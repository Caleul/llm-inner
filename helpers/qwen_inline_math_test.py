import subprocess
import tempfile
import unittest
from pathlib import Path
from qwen_inline_math import MathInliner


class InlineMathTests(unittest.TestCase):
    def execute(self, helpers, expression):
        inlined = MathInliner(helpers).expression(expression)
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / 'test.rs'
            source.write_text('#![allow(warnings)]\n' + helpers + '\nfn main(){'
                'let a=7.0f64;let b=-3.0f64;'
                f'let expected:f64={expression};let actual:f64={inlined};'
                'assert_eq!(expected.to_bits(),actual.to_bits());}')
            binary = source.with_suffix('')
            subprocess.run(['rustc', str(source), '-o', str(binary)], check=True, capture_output=True)
            subprocess.run([str(binary)], check=True)
        return inlined

    def test_argument_capture_and_early_return(self):
        self.execute('fn sub(a:f64,b:f64)->f64{if a>0.0{return a-b;} b-a}', 'sub(b,a)')
        self.execute('fn sub(a:f64,b:f64)->f64{if a>0.0{return a-b;} b-a}', 'sub(a,b)')

    def test_nested_producers_preserve_order_and_bits(self):
        source = 'fn add(a:f64,b:f64)->f64{a+b} fn product(a:f64)->f64{add(a,-a)*a}'
        result = self.execute(source, 'product(-0.0)')
        self.assertNotIn('product(', result)
        self.assertNotIn('add(', result)

    def test_unknown_recursive_and_hidden_calls_rejected(self):
        for source, expr in [('fn a(x:f64)->f64{a(x)}', 'a(1.0)'),
                             ('fn a(x:f64)->f64{external(x)}', 'a(1.0)'),
                             ('fn a(x:f64)->f64{x.sin()}', 'a(1.0)')]:
            with self.assertRaises(ValueError): MathInliner(source).expression(expr)

    def test_no_global_weights_or_runtime_state(self):
        with self.assertRaises(ValueError):
            MathInliner('static WEIGHT:f64=1.0;fn a(x:f64)->f64{x*WEIGHT}')
        for body in ['x*WEIGHT', 'loop {return x;}', 'for i in 0..2 { } x']:
            with self.assertRaises(ValueError): MathInliner('fn a(x:f64)->f64{' + body + '}')

    def test_original_f32_result_boundary_and_cast_precedence(self):
        self.execute('fn rounded(x:f32)->f32{x+1.0}', 'rounded(16777216.0) as f64')
        self.execute('fn literal()->f32{1.23456789}', 'literal() as f64')
        self.execute('fn nested(x:f64)->f64{let value=x;{let value=1u64;let _other=value+1;}let result=value+x;result}', 'nested(2.5)')
        self.execute('fn shifted(n:u64)->f64{let bits=1<<n;bits as f64}', 'shifted(31)')

    def test_exported_function_really_exists_and_has_no_math_calls(self):
        source='fn fused(a:f32,b:f32,c:f32)->f32{a.mul_add(b,c)}'
        expr=MathInliner(source).expression('fused(input[0],input[1],input[2])')
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'retained.rs'
            path.write_text('#[no_mangle]\npub fn actual(input:&[f32;3])->f32{' + expr + '}')
            asm=path.with_suffix('.s')
            subprocess.run(['rustc','--crate-type=lib','--emit=asm','-C','opt-level=3',
                str(path),'-o',str(asm)],check=True,capture_output=True)
            text=asm.read_text()
            self.assertIn('actual:',text)
            import re
            self.assertIsNone(re.search(r'^\s*(?:bl|blr|call|callq)\s+',text,re.M))


if __name__ == '__main__': unittest.main()

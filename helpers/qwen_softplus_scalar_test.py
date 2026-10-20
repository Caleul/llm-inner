import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_arm_closed_output import write_arm_outputs
from qwen_inline_math import MathInliner
from qwen_silu_scalar import silu_body
from qwen_softplus_scalar import softplus_body


class SoftplusTests(unittest.TestCase):
    def test_zero_nonfinite_and_extreme_branches_in_native_arm_body(self):
        # Fixed words from independently captured MLX exhaustive BF16 corpus.
        cases=[(0,0x3f31),(0x8000,0x3f31),(0x0001,0x3f31),(0x7f80,0x7f80),(0xff80,0),(0x7fc0,0x7fc0),(0xffc0,0x7fc0),(0x7f7f,0x7f7f),(0xff7f,0)]
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'model.rs'
            program=ScalarProgram(('X1',),(('X2','SoftplusBF16(X1)'),),('X2',))
            report=write_arm_outputs(p,program,code_blob=True,hardware_boundaries=True)
            self.assertFalse(report['externalMathCalls'])
            p.write_text(p.read_text()+'fn main(){'+''.join(f'assert_eq!((predict_logit0(&[f32::from_bits({word<<16}) as f64]) as f32).to_bits(),{expected<<16});' for word,expected in cases)+'}')
            subprocess.run(['rustc','--edition=2021',str(p),'-o',str(p.with_suffix(''))],check=True,capture_output=True)
            subprocess.run([str(p.with_suffix(''))],check=True)
    def test_incorporation_leaves_no_softplus_helper_calls_or_loops(self):
        body=MathInliner(silu_body()+softplus_body()).expression('qwen_softplus_bf16(x)')
        self.assertNotIn('qwen_softplus_bf16(',body)
        self.assertNotIn('qwen_exp_negative_abs(',body)
        self.assertNotIn('qwen_log_one_plus_small(',body)
        code='\n'.join(line.split('//',1)[0] for line in body.splitlines())
        self.assertNotRegex(code,r'\b(?:for|while|loop)\s')


if __name__=='__main__':unittest.main()

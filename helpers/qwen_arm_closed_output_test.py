import subprocess
import tempfile
import unittest
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_arm_closed_output import write_arm_outputs
from qwen_metal_scalar_expression import METAL_QMV_MATH


class ArmClosedOutputTests(unittest.TestCase):
    def test_independent_and_joint_boundaries_match_all_bf16_words(self):
        definitions=(('X3','R32(X1+X2)'),('X4','R32(X1*X2)'),
            ('X5','R32(X1/X2)'),('X6','FMA32(X1,X2,X1)'),
            ('X7','RBF16(X3)'),('X8','MetalPackedProduct(RBF16(X1),16.0,7.0)'))
        program=ScalarProgram(('X1','X2'),definitions,tuple(name for name,_ in definitions))
        expected=['metal_add(a,b)','metal_mul(a,b)','metal_div(a,b)',
            'metal_fma(a,b,a)','metal_bf16(metal_add(a,b))','metal_packed_product(metal_bf16(a),16.0,7.0)']
        with tempfile.TemporaryDirectory() as directory:
            for joint,hardware,blob in ((False,False,False),(True,False,False),(False,True,False),(True,True,False),(True,True,True)):
                path=Path(directory)/'outputs.rs'
                report=write_arm_outputs(path,program,joint=joint,hardware_boundaries=hardware,code_blob=blob)
                self.assertFalse(report['externalMathCalls']);self.assertFalse(report['runtimeGraph'])
                self.assertEqual(report['outputFunctions'],1 if joint else 6)
                actual='predict_all_logits(&[a,b])' if joint else '['+','.join(f'predict_logit{i}(&[a,b])' for i in range(6))+']'
                harness='fn main(){let mut seed=38u32;for index in 0..2065536u32{let word=if index<65536{index<<16}else{seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);seed};let a=f32::from_bits(word) as f64;let b=f32::from_bits(word.rotate_left(17)) as f64;let before:u64;unsafe{std::arch::asm!("mrs {value}, fpcr",value=out(reg)before,options(nomem,nostack));}let actual='+actual+';let after:u64;unsafe{std::arch::asm!("mrs {value}, fpcr",value=out(reg)after,options(nomem,nostack));}assert_eq!(before,after);let expected=['+','.join(expected)+'];for i in 0..6{assert_eq!(actual[i].to_bits(),expected[i].to_bits(),"word {} output {}",word,i);}}}'
                with path.open('a') as stream:stream.write(METAL_QMV_MATH+harness)
                binary=path.with_suffix('')
                subprocess.run(['rustc','--edition=2021','--cap-lints','allow','-O',str(path),'-o',str(binary)],check=True,capture_output=True)
                subprocess.run([str(binary)],check=True)
                for assembly in Path(directory).glob('closed-*.asm'):
                    text=assembly.read_text()
                    self.assertNotIn('bl ',text);self.assertNotIn('blr ',text)
                    self.assertNotIn('adrp ',text)


if __name__=='__main__':unittest.main()

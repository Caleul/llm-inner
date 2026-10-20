from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from qwen_structural_compiler import literal
from qwen_structural_numeric import METAL_CONTRACT
from qwen_structural_rust import emit


class PackedProductTests(unittest.TestCase):
    def test_generated_rust_preserves_native_packed_threshold_and_rounding(self):
        if not shutil.which('rustc'):self.skipTest('Rust compiler unavailable')
        outputs=[]
        combinations=[(d,q) for d in (16,256,4096) for q in (0,1,7,15)]
        for d,q in combinations:
            outputs.append({'kind':'numeric','dtype':'f64','operator':'MetalPackedProduct',
                'args':[{'kind':'input','dtype':'f64','name':'X1'},literal(d),literal(q)]})
        document={'inputs':[{'name':'X1','dtype':'f64'}],'definitions':[],
            'outputs':outputs,'numericContract':{'backend':METAL_CONTRACT}}
        source=emit(document)+'''\nfn mf(x:f32)->f32{let w=x.to_bits();if w&0x7fffffff>0x7f800000{f32::from_bits(0x7fc00000)}else if w&0x7fffffff<0x00800000{f32::from_bits(w&0x80000000)}else{x}}
fn main(){
'''
        words={0,0x80000000,1,0x7fffff,0x800000,0x3f800000,0x7f7fffff,0x7f800000,0x7fc12345}
        for exponent in (4,8,12):
            boundary=(127-126+exponent)<<23
            words.update((boundary-1,boundary,boundary+1))
        words.update(word|0x80000000 for word in tuple(words))
        for word in sorted(words):
            source+=f'{{let x=f32::from_bits({word}u32);let input=[x as f64];let y=predict_all(&input);'
            for row,(d,q) in enumerate(combinations):
                source+=f'let expected=if x.to_bits()&0x7fffffff<({d}.0f32*f32::MIN_POSITIVE).to_bits(){{f32::from_bits(x.to_bits()&0x80000000)}}else{{mf(mf(x)*{q}.0f32)}} as f64;assert_eq!(y[{row}].to_bits(),expected.to_bits());assert_eq!(logit_{row}(&input).to_bits(),expected.to_bits());'
            source+='}\n'
        source+='}\n'
        with tempfile.TemporaryDirectory(prefix='qwen-closed-packed-') as folder:
            root=Path(folder);(root/'main.rs').write_text(source)
            compiled=subprocess.run(['rustc','--edition=2021',str(root/'main.rs'),'-o',str(root/'check')],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            ran=subprocess.run([str(root/'check')],capture_output=True,text=True)
            self.assertEqual(ran.returncode,0,ran.stderr)

    def test_unfixed_constants_and_uncertified_divisor_are_rejected(self):
        node={'kind':'numeric','dtype':'f64','operator':'MetalPackedProduct',
            'args':[{'kind':'input','dtype':'f64','name':'X1'},literal(2),literal(1)]}
        document={'inputs':[{'name':'X1','dtype':'f64'}],'definitions':[],
            'outputs':[node],'numericContract':{'backend':METAL_CONTRACT}}
        with self.assertRaisesRegex(ValueError,'geometry'):emit(document)
        node['args'][1]={'kind':'input','dtype':'f64','name':'X1'}
        with self.assertRaisesRegex(ValueError,'Fixed'):emit(document)
        node['args'][1]=literal(16)
        node['args'][2]=literal(False)
        with self.assertRaisesRegex(ValueError,'signature'):emit(document)


if __name__=='__main__':unittest.main()

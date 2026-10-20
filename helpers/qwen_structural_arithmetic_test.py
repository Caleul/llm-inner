from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from qwen_structural_f32 import lower_document
from qwen_structural_numeric import METAL_CONTRACT
from qwen_structural_rust import emit


def model():
    args=[{'kind':'input','dtype':'f64','name':'X1'},{'kind':'input','dtype':'f64','name':'X2'}]
    return {'inputs':[{'name':'X1','dtype':'f64'},{'name':'X2','dtype':'f64'}],'definitions':[],
        'outputs':[{'kind':'numeric','dtype':'f64','operator':'R32',
            'args':[{'kind':'binary','dtype':'f64','operator':op,'args':args}]} for op in ('add','sub','mul')],
        'numericContract':{'backend':METAL_CONTRACT}}


class ArithmeticLoweringTests(unittest.TestCase):
    def test_actual_rust_against_native_f32_order_rounding_and_ftz(self):
        if not shutil.which('rustc'):self.skipTest('Rust compiler unavailable')
        document=model();lowered=lower_document(document)
        self.assertEqual(lowered['f32ConversionLowering']['orderedArithmeticLowered'],3)
        self.assertEqual(lowered['f32ConversionLowering']['arithmeticBoundariesRetained'],0)
        # Shared converted operands, then one separate ordered F64 operation
        # for each result. These are complete local producers, not activations.
        self.assertEqual(len(lowered['definitions']),5)
        source=emit(document)+'''\nfn mf(x:f32)->f32{let w=x.to_bits();if w&0x7fffffff>0x7f800000{f32::from_bits(0x7fc00000)}else if w&0x7fffffff<0x00800000{f32::from_bits(w&0x80000000)}else{x}}
fn main(){
'''
        words=[0,0x80000000,1,0x80000001,0x7fffff,0x800000,0x80800000,
            0x3f800000,0x3f800001,0xbf800000,0x33800000,0x33000000,
            0x7f7fffff,0xff7fffff,0x7f800000,0xff800000,0x7fc12345]
        pairs=[(struct.unpack('>f',struct.pack('>I',a))[0],struct.unpack('>f',struct.pack('>I',b))[0])
            for a in words for b in words]
        pairs.extend([(1.0+2**-24,1.0+2**-52),(2**-126-2**-150,2.0),(2**100,2**-100)])
        for a,b in pairs:
            av,bv=(struct.unpack('>Q',struct.pack('>d',value))[0] for value in (a,b))
            source+=f'{{let x=[f64::from_bits({av}u64),f64::from_bits({bv}u64)];let a=mf(x[0] as f32);let b=mf(x[1] as f32);let expected=[mf(a+b) as f64,mf(a-b) as f64,mf(a*b) as f64];let y=predict_all(&x);'
            for i in range(3):source+=f'assert_eq!(y[{i}].to_bits(),expected[{i}].to_bits());assert_eq!(logit_{i}(&x).to_bits(),expected[{i}].to_bits());'
            source+='}\n'
        source+='}\n'
        with tempfile.TemporaryDirectory(prefix='qwen-ordered-f32-') as folder:
            root=Path(folder);(root/'main.rs').write_text(source)
            compiled=subprocess.run(['rustc','--edition=2021',str(root/'main.rs'),'-o',str(root/'check')],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            result=subprocess.run([str(root/'check')],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)

    def test_conditional_arithmetic_is_not_hoisted_outside_its_arm(self):
        document=model()
        expression=document['outputs'][0]
        document['outputs']=[{'kind':'branch','dtype':'f64','arms':[
            {'condition':{'kind':'compare','dtype':'bool','operator':'gt','args':[
                document['inputs'][0]|{'kind':'input'}, {'kind':'literal','dtype':'f64','bits':'0000000000000000'}]},'value':expression},
            {'condition':{'kind':'literal','dtype':'bool','value':True},'value':{'kind':'literal','dtype':'f64','bits':'8000000000000000'}}]}]
        lowered=lower_document(document)
        self.assertEqual(lowered['definitions'],[])
        self.assertEqual(lowered['outputs'][0]['arms'][1]['value']['bits'],'8000000000000000')

    def test_common_condition_discards_unreachable_fused_boundary(self):
        document=model()
        guard={'kind':'compare','dtype':'bool','operator':'gt','args':[
            {'kind':'input','dtype':'f64','name':'X1'}, {'kind':'literal','dtype':'f64','bits':'0000000000000000'}]}
        fallback={'kind':'numeric','dtype':'f64','operator':'FMA32','args':[
            {'kind':'input','dtype':'f64','name':'X1'}]*3}
        inner={'kind':'branch','dtype':'f64','arms':[
            {'condition':guard,'value':document['outputs'][0]},
            {'condition':{'kind':'literal','dtype':'bool','value':True},'value':fallback}]}
        document['outputs']=[{'kind':'branch','dtype':'f64','arms':[
            {'condition':guard,'value':inner},
            {'condition':{'kind':'literal','dtype':'bool','value':True},
                'value':{'kind':'literal','dtype':'f64','bits':'8000000000000000'}}]}]
        # FMA remains unsupported, so admission here requires proving this
        # exact occurrence unreachable before expanding its dependencies.
        source=emit(document)
        self.assertNotIn('FMA32',source)


if __name__=='__main__':unittest.main()

import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from qwen_structural_compiler import literal
from qwen_structural_numeric import METAL_CONTRACT, lower
from qwen_structural_rust import emit


def candidate():
    x={'kind':'input','dtype':'f64','name':'X1'}
    r32={'kind':'numeric','dtype':'f64','operator':'R32','args':[x]}
    local={'kind':'local','dtype':'f64','name':'X2'}
    return {'inputs':[{'name':'X1','dtype':'f64'}],
        'definitions':[{'name':'X2','expression':r32}],
        'outputs':[{'kind':'numeric','dtype':'f64','operator':'RBF16','args':[local]},local],
        'numericContract':{'backend':METAL_CONTRACT}}


class NumericPipelineTests(unittest.TestCase):
    def test_automatic_rust_pipeline_and_local_proofs(self):
        if not shutil.which('rustc'):self.skipTest('Rust compiler unavailable')
        model=candidate();result=lower(model)
        self.assertEqual(result['bf16Lowering']['converted'],1)
        self.assertEqual(result['f32ConversionLowering']['converted'],1)
        self.assertFalse(result['finalArtifactAdmitted'])
        source=emit(model)+'\nfn main(){\n'
        values=[0.0,-0.0,1.0+2.0**-8,1.0+3.0*2.0**-8,
            2.0**-126-2.0**-150,2.0**-133,2.0**128-2.0**103,math.inf,math.nan]
        # A/B/A revisits are executed through both independent functions.
        for value in values+list(reversed(values))+values:
            bits=struct.unpack('>Q',struct.pack('>d',value))[0]
            try:f32=struct.unpack('>I',struct.pack('>f',value))[0]
            except OverflowError:f32=0xff800000 if value<0 else 0x7f800000
            if f32&0x7fffffff>0x7f800000:f32=0x7fc00000
            elif f32&0x7fffffff<0x00800000:f32&=0x80000000
            bf16=0x7fc00000 if f32&0x7fffffff>0x7f800000 else (f32+0x7fff+((f32>>16)&1))&0xffff0000
            wanted=[struct.unpack('>Q',struct.pack('>d',struct.unpack('>f',struct.pack('>I',word))[0]))[0]
                for word in (bf16,f32)]
            source+=f'let x=[f64::from_bits({bits}u64)];let y=predict_all(&x);'
            for row,expected in enumerate(wanted):
                source+=f'assert_eq!(y[{row}].to_bits(),{expected}u64);assert_eq!(logit_{row}(&x).to_bits(),{expected}u64);'
            source+='\n'
        source+='}\n'
        with tempfile.TemporaryDirectory(prefix='qwen-numeric-pipeline-') as folder:
            root=Path(folder);(root/'main.rs').write_text(source)
            compiled=subprocess.run(['rustc','--edition=2021',str(root/'main.rs'),'-o',str(root/'check')],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            ran=subprocess.run([str(root/'check')],capture_output=True,text=True)
            self.assertEqual(ran.returncode,0,ran.stderr)

    def test_backend_and_arithmetic_are_not_silently_reinterpreted(self):
        model=candidate();model['numericContract']['backend']='unknown'
        with self.assertRaisesRegex(ValueError,'backend'):emit(model)
        model=candidate()
        model['definitions'][0]['expression']['args'][0]={'kind':'binary','dtype':'f64','operator':'div',
            'args':[{'kind':'input','dtype':'f64','name':'X1'},literal(1.0)]}
        with self.assertRaisesRegex(ValueError,'Unlowered numeric boundary: R32'):emit(model)


if __name__=='__main__':unittest.main()

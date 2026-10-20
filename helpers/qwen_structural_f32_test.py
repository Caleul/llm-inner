import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

from qwen_structural_compiler import literal
from qwen_structural_f32 import lower_document
from qwen_structural_rust import emit


def document():
    return {'inputs':[{'name':'X1','dtype':'f64'}],'definitions':[],
        'outputs':[{'kind':'numeric','dtype':'f64','operator':'R32',
            'args':[{'kind':'input','dtype':'f64','name':'X1'}]}]}


class F32ConversionTests(unittest.TestCase):
    def test_actual_rust_conversion_boundaries_and_special_values(self):
        if not shutil.which('rustc'):self.skipTest('Rust compiler unavailable')
        values=[0.0,-0.0,math.inf,-math.inf,math.nan,2.0**-1074,2.0**1023]
        for center in (2.0**-126-2.0**-150,2.0**-126,1.0+2.0**-24,
                1.0+3.0*2.0**-24,2.0**128-2.0**103):
            values.extend([math.nextafter(center,0),center,math.nextafter(center,math.inf)])
        values.extend([-value for value in values])
        source=emit(lower_document(document()))+'\nfn main(){\n'
        for value in values:
            bits=struct.unpack('>Q',struct.pack('>d',value))[0]
            try:word=struct.unpack('>I',struct.pack('>f',value))[0]
            except OverflowError:word=0xff800000 if value<0 else 0x7f800000
            if word&0x7fffffff>0x7f800000:word=0x7fc00000
            elif word&0x7fffffff<0x00800000:word&=0x80000000
            expected=struct.unpack('>Q',struct.pack('>d',struct.unpack('>f',struct.pack('>I',word))[0]))[0]
            source+=f'let x=[f64::from_bits({bits}u64)];assert_eq!(predict_all(&x)[0].to_bits(),{expected}u64);assert_eq!(logit_0(&x).to_bits(),{expected}u64);\n'
        source+='}\n'
        with tempfile.TemporaryDirectory(prefix='qwen-f32-conversion-') as folder:
            root=Path(folder);(root/'main.rs').write_text(source)
            built=subprocess.run(['rustc','--edition=2021',str(root/'main.rs'),'-o',str(root/'check')],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            ran=subprocess.run([str(root/'check')],capture_output=True,text=True)
            self.assertEqual(ran.returncode,0,ran.stderr)

    def test_arithmetic_boundary_cannot_be_replaced_by_f64_cast(self):
        source=document()
        source['outputs'][0]['args'][0]={'kind':'binary','dtype':'f64','operator':'div',
            'args':[{'kind':'input','dtype':'f64','name':'X1'},literal(1.0)]}
        result=lower_document(source)
        self.assertEqual(result['f32ConversionLowering']['converted'],0)
        self.assertEqual(result['f32ConversionLowering']['arithmeticBoundariesRetained'],1)
        with self.assertRaisesRegex(ValueError,'Unlowered numeric boundary'):emit(result)


if __name__=='__main__':unittest.main()

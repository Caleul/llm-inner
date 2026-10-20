import math
import struct
import tempfile
import unittest
from pathlib import Path
from qwen_compile_store import CompileStore
from qwen_gated_norm import normalize


class Reader:
    def __init__(self):
        self.tensors={'norm':(struct.pack('<128H',*([0x4000]+[0x3f80]*127)),0,{'dtype':'BF16','shape':[128]})}
    def stored(self,name,i):return struct.unpack_from('<H',self.tensors[name][0],2*i)[0]


class GatedNormTests(unittest.TestCase):
    def test_actual_coefficients_head_local_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs=tuple('X'+str(i+1) for i in range(256))
            with CompileStore(Path(directory)/'store.sqlite',inputs,{'dtype':'BF16'}) as store:
                outputs=normalize(store,Reader(),'norm',inputs,heads=2)
                serial=store.serial
                self.assertEqual(outputs,normalize(store,Reader(),'norm',inputs,heads=2))
                self.assertEqual(store.serial,serial)
                program=store.program(outputs[:128])
                functions={'R32':lambda x:x,'RBF16':lambda x:x,'RMSRSqrt32':lambda x:1/math.sqrt(x)}
                values=[.5]*256
                original=program.evaluate(values,functions)
                self.assertAlmostEqual(original[0],2/math.sqrt(1+4e-6))
                self.assertEqual(original[0],2*original[1])
                values[128:]=[100.]*128
                self.assertEqual(original,program.evaluate(values,functions))
                values[127]=2.
                self.assertNotEqual(original,program.evaluate(values,functions))

    def test_geometry_dtype_and_unresolved_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            with CompileStore(Path(directory)/'store.sqlite',('X1',),{'dtype':'F32'}) as store:
                for values,kwargs in ((('X1',)*128,{'heads':1}), (('X99',)*128,{'heads':1}), ((),{}), (('X1',)*128,{'heads':0})):
                    with self.assertRaises(ValueError):normalize(store,Reader(),'norm',values,**kwargs)


if __name__=='__main__':unittest.main()

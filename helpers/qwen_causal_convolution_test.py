import json
import struct
import tempfile
import unittest
from pathlib import Path
from qwen_compile_store import CompileStore
from qwen_causal_convolution import convolution


class Reader:
    def __init__(self):
        self.tensors={'conv':(struct.pack('<HHH',0x3f80,0x4000,0x4040),0,{'dtype':'BF16','shape':[1,3,1]})}


class CausalConvolutionTests(unittest.TestCase):
    def test_temporal_bindings_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            with CompileStore(Path(directory)/'state.sqlite',('X1','X2'),{'dtype':'BF16'}) as store:
                result=convolution(store,Reader(),'conv',(('X1',),('X2',)))
                self.assertEqual(result,convolution(store,Reader(),'conv',(('X1',),('X2',))))
                program=store.program(result[1])
                # Build-time unrolling includes the previous position, rather
                # than treating each sequence position as an independent case.
                self.assertTrue(any('X1' in text for _,text in program.definitions))
                self.assertTrue(any('X2' in text for _,text in program.definitions))
                functions={'FMA32':lambda a,b,c:a*b+c,'RBF16':lambda x:x,'SiluBF16':lambda x:x}
                self.assertEqual(program.evaluate((5,7),functions),(31,))
                self.assertEqual(store.program(result[0]).evaluate((5,7),functions),(15,))
                changed=Reader();changed.tensors['conv']=(struct.pack('<HHH',0x3f80,0x4000,0x4080),0,changed.tensors['conv'][2])
                with self.assertRaises(ValueError):convolution(store,changed,'conv',(('X1',),('X2',)))
    def test_missing_history_and_unresolved_input_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with CompileStore(Path(directory)/'state.sqlite',('X1',),{'dtype':'BF16'}) as store:
                for sequence in ((),(('X99',),),(('X1','X1'),)):
                    with self.assertRaises(ValueError):convolution(store,Reader(),'conv',sequence)


if __name__=='__main__':unittest.main()

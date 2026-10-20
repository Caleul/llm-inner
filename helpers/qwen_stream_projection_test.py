import struct
import tempfile
import unittest
from pathlib import Path
from qwen_compile_store import CompileStore
from qwen_stream_projection import project,literal,GlobalProducers
from direct_sympy_scalar import ScalarProgram


class Reader:
    def __init__(self):
        self.name='matrix.weight';self.tensors={}
        for suffix,kind,shape,data in [('.weight','U32',[2,64],struct.pack('<128I',*([0x88888888]*64+[0x77777777]*64))),
            ('.scales','BF16',[2,8],struct.pack('<16H',*([0x3f80]*16))),
            ('.biases','BF16',[2,8],bytes(32))]:
            self.tensors['matrix'+suffix]=(data,0,{'dtype':kind,'shape':shape})
    def stored(self,name,row,column):
        data,_,info=self.tensors[name];size=4 if info['dtype']=='U32' else 2
        return struct.unpack_from('<I' if size==4 else '<H',data,(row*info['shape'][1]+column)*size)[0]


class StreamProjectionTests(unittest.TestCase):
    def test_all_rows_resume_and_coefficient_changes_are_detected(self):
        inputs=tuple(f'X{i+1}' for i in range(512));reader=Reader()
        with tempfile.TemporaryDirectory() as directory:
            with CompileStore(Path(directory)/'compiler.sqlite',inputs,{'dtype':'BF16'}) as store:
                outputs,report=project(store,reader,reader.name,inputs,bf16_inputs=True)
                self.assertTrue(report['allRows']);self.assertEqual(len(outputs),2)
                count=store.serial
                self.assertEqual(project(store,reader,reader.name,inputs,bf16_inputs=True)[0],outputs)
                self.assertEqual(count,store.serial)
                candidate=store.program(outputs);self.assertEqual(candidate.inputs,inputs)
                data,start,info=reader.tensors[reader.name];reader.tensors[reader.name]=(b'\0'+data[1:],start,info)
                with self.assertRaises(ValueError):project(store,reader,reader.name,inputs,bf16_inputs=True)
    def test_external_or_uncertified_activations_rejected(self):
        inputs=tuple(f'X{i+1}' for i in range(512));reader=Reader()
        with tempfile.TemporaryDirectory() as directory:
            with CompileStore(Path(directory)/'compiler.sqlite',inputs,{'dtype':'F32'}) as store:
                with self.assertRaises(ValueError):project(store,reader,reader.name,inputs,bf16_inputs=True)
                with self.assertRaises(ValueError):project(store,reader,reader.name,inputs[:-1]+('X9000000',),bf16_inputs=True)
                self.assertEqual(store.serial,1)
    def test_template_names_cannot_capture_global_producers(self):
        inputs=('X999999901','X1')
        with tempfile.TemporaryDirectory() as directory:
            with CompileStore(Path(directory)/'compiler.sqlite',inputs,{}) as store:
                builder=GlobalProducers(store,inputs)
                result=builder.add(*inputs)
                self.assertEqual(store.program((result,)).definitions[0][1],'R32(X999999901 + X1)')
        self.assertEqual(literal(0x8000),'-0.0')


if __name__=='__main__':unittest.main()

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import tracemalloc
import unittest

from qwen_structural_compiler import StructuralCompiler
from qwen_structural_inputs import ScalarInputs, decode
from qwen_structural_rust import emit
from qwen_compile_store import CompileStore
from qwen_stream_store_export import export_closure
from direct_sympy_scalar import ScalarProgram
from qwen_structural_numeric import METAL_CONTRACT


class InputRangeTests(unittest.TestCase):
    def test_largest_context_inputs_compile_without_materializing_names(self):
        count=262143*5120
        tracemalloc.start()
        try:
            inputs=ScalarInputs(1,count)
            document=StructuralCompiler(inputs).document([
                {'kind':'input','dtype':'f64','name':f'X{count}'}])
            source=emit({'inputs':document['inputs'],'definitions':[],'outputs':document['outputs']})
            self.assertIn(f'input[{count-1}]',source)
            self.assertIn(f'input.len(),{count}',source)
            self.assertLess(len(json.dumps(document)),4096)
            self.assertLess(tracemalloc.get_traced_memory()[1],5*1024*1024)
        finally:tracemalloc.stop()

    def test_implicit_membership_ports_and_input_validation(self):
        original=ScalarInputs(5,3)
        self.assertEqual(original.index('X7'),2)
        self.assertNotIn('X4',original)
        self.assertNotIn('X05',original)
        ports=original+('X8','X9')
        self.assertIn('X9',ports)
        self.assertNotIn('X9',original)
        with self.assertRaises(ValueError):ports.descriptor()
        with self.assertRaises(ValueError):original+('X7',)
        self.assertEqual(decode(original.descriptor()),original)

    def test_rust_independent_and_joint_functions_use_interval_coordinates(self):
        if not shutil.which('rustc'):self.skipTest('Rust compiler unavailable')
        inputs=ScalarInputs(5,3)
        model={'inputs':inputs.descriptor(),'definitions':[],
            'outputs':[{'kind':'input','dtype':'f64','name':'X7'}]}
        source=emit(model)+'\nfn main(){let x=[1.0f64,2.0,3.0];assert_eq!(predict_all(&x),[3.0]);assert_eq!(logit_0(&x),3.0);}\n'
        with tempfile.TemporaryDirectory(prefix='qwen-input-range-') as folder:
            root=Path(folder);(root/'main.rs').write_text(source)
            compiled=subprocess.run(['rustc','--edition=2021',str(root/'main.rs'),'-o',str(root/'check')],capture_output=True,text=True)
            self.assertEqual(compiled.returncode,0,compiled.stderr)
            ran=subprocess.run([str(root/'check')],capture_output=True,text=True)
            self.assertEqual(ran.returncode,0,ran.stderr)

    def test_persistent_and_streaming_closure_keep_largest_input_interval(self):
        inputs=ScalarInputs(1,262143*5120)
        with tempfile.TemporaryDirectory(prefix='qwen-input-store-') as folder:
            root=Path(folder);path=root/'compiler.sqlite'
            with CompileStore(path,inputs,{'dtype':'BF16'}) as store:
                outputs=store.append('last-input-conversion',ScalarProgram(('X1',),
                    (('X2','R32(X1)'),),('X2',)),{'X1':f'X{inputs.count}'})
                doc=store.structured_program(outputs)
                self.assertEqual(doc['inputs'],inputs.descriptor())
                doc['numericContract']={'backend':METAL_CONTRACT}
                self.assertIn(f'input[{inputs.count-1}]',emit(doc))
                with self.assertRaisesRegex(ValueError,'structural or streaming'):store.program(outputs)
                report=export_closure(path,outputs,root/'closure.json')
                self.assertEqual(report['producers'],1)
                self.assertEqual(json.loads((root/'closure.json').read_text())['typedProgram']['inputs'],inputs.descriptor())
            with CompileStore(path,inputs,{'dtype':'BF16'}) as store:
                self.assertEqual(store.structured_program(outputs)['inputs'],inputs.descriptor())


if __name__=='__main__':unittest.main()

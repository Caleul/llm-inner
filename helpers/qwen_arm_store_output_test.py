import subprocess
import tempfile
import unittest
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_compile_store import CompileStore
from qwen_arm_store_output import write_arm_store_output


class ArmStoreTests(unittest.TestCase):
    def test_disk_closure_has_no_intermediate_inputs_and_executes_without_state(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);db=p/'compiler.sqlite'
            with CompileStore(db,('X1',),{}) as store:
                outputs=store.append('stage',ScalarProgram(('X1',),(('X2','R32(X1+1.0)'),('X3','R32(X1*2.0)'),('X4','R32(X2+X3)'),('X5','R32(X1-99.0)')),('X4','X2')))
            source=p/'model.rs';report=write_arm_store_output(source,db,outputs)
            self.assertEqual(report['localProducers'],3);self.assertEqual(report['inputCoordinates'],1)
            source.write_text(source.read_text()+'fn main(){assert_eq!(predict_all_logits(&[2.0]),[7.0,3.0]);}')
            binary=p/'model';subprocess.run(['rustc','--edition=2021',str(source),'-o',str(binary)],check=True,capture_output=True)
            for pattern in ('*.rs','*.asm','*.bin','*.o','*.sqlite'):
                for file in p.glob(pattern):file.unlink()
            subprocess.run([str(binary)],check=True)
    def test_missing_producer_keeps_existing_source(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);db=p/'compiler.sqlite'
            with CompileStore(db,('X1',),{}):pass
            source=p/'model.rs';source.write_text('preserve')
            with self.assertRaises(ValueError):write_arm_store_output(source,db,('X99',))
            self.assertEqual(source.read_text(),'preserve')


if __name__=='__main__':unittest.main()

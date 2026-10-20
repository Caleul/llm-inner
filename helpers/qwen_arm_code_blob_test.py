import os
import sys
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_arm_closed_output import write_arm_outputs
from qwen_arm_code_blob import text_section


class CodeBlobTests(unittest.TestCase):
    def test_binary_needs_no_source_object_or_blob_at_runtime(self):
        program=ScalarProgram(('X1',),(('X2','RBF16(R32(X1*2.0))'),),('X2',))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.rs';report=write_arm_outputs(path,program,code_blob=True,hardware_boundaries=True)
            self.assertEqual(report['compileTimeCodeBlobs'][0]['unresolvedRelocations'],0)
            path.write_text(path.read_text()+'fn main(){assert_eq!(predict_logit0(&[1.25]),2.5);}')
            binary=path.with_suffix('')
            subprocess.run(['rustc','--edition=2021',str(path),'-o',str(binary)],check=True,capture_output=True)
            for extension in ('*.asm','*.bin','*.o','*.rs'):
                for artifact in Path(directory).glob(extension):artifact.unlink()
            subprocess.run([str(binary)],check=True)
    def test_storage_layout_is_reproducible_across_hash_seeds(self):
        script="""import sys,json
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_arm_closed_output import write_arm_outputs
p=ScalarProgram(('X1',),(('X2','R32(X1+1.0)'),('X3','R32(X1+2.0)'),('X4','R32(X2+X3)'),('X5','R32(X1+3.0)'),('X6','R32(X4+X5)')),('X6',))
r=write_arm_outputs(Path(sys.argv[1])/'model.rs',p,code_blob=True,hardware_boundaries=True)
print(r['compileTimeCodeBlobs'][0]['sha256'])
"""
        with tempfile.TemporaryDirectory() as directory:
            hashes=[]
            for seed in ('11','29'):
                path=Path(directory)/seed;path.mkdir()
                environment=dict(os.environ,PYTHONHASHSEED=seed,PYTHONPATH=str(Path(__file__).resolve().parent))
                hashes.append(subprocess.run([sys.executable,'-c',script,str(path)],env=environment,check=True,capture_output=True,text=True).stdout.strip())
            self.assertEqual(hashes[0],hashes[1])

    def test_external_math_relocation_and_truncated_object_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'external.s';path.write_text('.text\n.globl _probe\n_probe:\nbl _external_math\nret\n')
            obj=path.with_suffix('.o')
            subprocess.run(['/usr/bin/clang','-arch','arm64','-c',str(path),'-o',str(obj)],check=True,capture_output=True)
            with self.assertRaises(ValueError):text_section(obj)
            obj.write_bytes(obj.read_bytes()[:36])
            with self.assertRaises(ValueError):text_section(obj)


if __name__=='__main__':unittest.main()

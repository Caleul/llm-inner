"""Prove assembly transport preserves compiled code and propagates failures."""
import gzip
import hashlib
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from qwen_inline_stage_compilation import audit_file
from qwen_stream_assembly import compile_stream, discover_intermediate


class AssemblyStreamTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('rustc'), 'Rust compiler unavailable')
    def test_real_internal_stream_has_identical_assembly_binary_and_f32_result(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'data.bin').write_bytes(bytes((i*97+i//11)%256 for i in range(1024*1024)))
            source = root/'probe.rs'
            source.write_text('fn main(){let data=std::hint::black_box(include_bytes!("data.bin"));let x=std::hint::black_box(0.25f32);print!("{}:{:08x}",data[0],(x*x+2.0).to_bits());}')
            binary = root/'probe'
            command = ['rustc','--edition=2021','-Ccodegen-units=1','--emit=asm,link',str(source),'-o',str(binary)]
            subprocess.run(command,check=True,capture_output=True,timeout=30)
            expected_assembly = binary.with_suffix('.s').read_bytes()
            expected_binary = hashlib.sha256(binary.read_bytes()).hexdigest()
            expected_output = subprocess.check_output([str(binary)])
            intermediate, _ = discover_intermediate(command,source,binary,root/'discovery')
            archive = root/'captured.s.gz'
            _, metadata = compile_stream(command,archive,
                lambda args:subprocess.run(args,check=True,capture_output=True,timeout=30),
                intermediate=intermediate)
            with gzip.open(archive,'rb') as stream:
                self.assertEqual(stream.read(),expected_assembly)
            self.assertEqual(hashlib.sha256(binary.read_bytes()).hexdigest(),expected_binary)
            self.assertEqual(subprocess.check_output([str(binary)]),expected_output)
            self.assertTrue(metadata['intermediateAssemblyStreamed'])
            self.assertTrue(metadata['finalAssemblyCopyStubbed'])
            self.assertLess(metadata['archiveBytes'],metadata['uncompressedBytes']//4)

    @unittest.skipUnless(shutil.which('rustc'), 'Rust compiler unavailable')
    def test_compiler_failure_before_writing_does_not_leave_blocked_consumer(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'invalid.rs';source.write_text('fn main( {')
            command=['rustc','--edition=2021','-Ccodegen-units=1','--emit=asm,link',str(source),'-o',str(root/'invalid')]
            with self.assertRaises(subprocess.CalledProcessError):
                compile_stream(command,root/'invalid.s.gz',
                    lambda args:subprocess.run(args,check=True,capture_output=True,timeout=30),
                    intermediate=root/'internal.rcgu.s')
            self.assertFalse((root/'internal.rcgu.s').exists())

    def test_compressed_audit_rejects_surviving_math_transfer(self):
        with tempfile.TemporaryDirectory() as folder:
            archive=Path(folder)/'assembly.s.gz'
            with gzip.open(archive,'wt') as stream:stream.write('bl __qwen_compile_stage_0\n')
            with self.assertRaisesRegex(ValueError,'survived'):audit_file(archive,1)


if __name__=='__main__':unittest.main()

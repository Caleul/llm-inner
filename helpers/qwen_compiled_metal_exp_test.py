import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from qwen_compiled_metal_exp import source


LIBRARY=Path('/Users/caleul/Documents/Work/Projects/llm-inner/.venv-qwen/lib/python3.12/site-packages/mlx/lib/mlx.metallib')


class CompiledMetalExpTests(unittest.TestCase):
    def test_emission_uses_compiled_data_and_no_shader_source(self):
        value=source(LIBRARY)
        self.assertIn('newLibraryWithData:error:',value)
        self.assertNotIn('newLibraryWithSource:',value)
        self.assertNotIn('newLibraryWithURL:',value)
        self.assertIn('setBytes:length:atIndex:',value)
        self.assertNotIn('metal::precise::exp(',value)
    def test_sigmoid_selector_is_fixed_at_compile_time(self):
        value=source(LIBRARY,'sigmoid')
        self.assertIn('string("v_Sigmoidfloat32float32")',value)
        self.assertNotIn('v_Expfloat32float32',value)
        with self.assertRaises(ValueError):source(LIBRARY,'arbitrary-function')
    @unittest.skipUnless(LIBRARY.exists(),'Compiled MLX Metal library unavailable')
    def test_executable_runs_after_its_compile_time_library_and_source_are_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);library=p/'compiled.metallib';shutil.copyfile(LIBRARY,library)
            rust=p/'exp.rs';rust.write_text(source(library));binary=p/'exp'
            subprocess.run(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(binary)],check=True,capture_output=True)
            library.unlink();rust.unlink()
            words=(0,0x80000000,0x7f800000,0xff800000)
            data=struct.pack('<4I',*words)
            output=subprocess.run([str(binary)],input=data,check=True,capture_output=True).stdout
            self.assertEqual(struct.unpack('<4I',output),(0x3f800000,0x3f800000,0x7f800000,0))

    @unittest.skipUnless(LIBRARY.exists(),'Compiled MLX Metal library unavailable')
    def test_cached_pipeline_uses_new_buffers_for_distinct_calls_without_source(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);library=p/'compiled.metallib';shutil.copyfile(LIBRARY,library)
            value=source(library,'sigmoid',cache_pipeline=True)
            self.assertIn('static PIPELINE:std::sync::OnceLock',value)
            value=value[:value.index('fn main()')]+'''fn main(){
                let inputs=[[0.0f32,f32::INFINITY],[f32::NEG_INFINITY,0.0f32]];
                let mut output=Vec::new();
                for input in inputs {for x in unsafe{evaluate(&input)}{output.extend_from_slice(&x.to_le_bytes());}}
                std::io::stdout().write_all(&output).unwrap();
            }'''
            rust=p/'sigmoid.rs';rust.write_text(value);binary=p/'sigmoid'
            subprocess.run(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(binary)],check=True,capture_output=True)
            library.unlink();rust.unlink()
            output=subprocess.run([str(binary)],check=True,capture_output=True).stdout
            self.assertEqual(struct.unpack('<4I',output),(0x3f000000,0x3f800000,0,0x3f000000))


if __name__=='__main__':unittest.main()

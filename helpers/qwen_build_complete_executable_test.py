import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from qwen_build_complete_executable import build,sha,VALIDATION_ENTRY,embedded_assets

class CompleteExecutableBuildTests(unittest.TestCase):
    def test_included_model_or_tokenizer_asset_mutation_refuses_build(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();asset=root/'tokenizer.json';asset.write_bytes(b'original tokenizer')
            source=root/'owner.rs';source.write_text('static TOKENIZER:&[u8]=include_bytes!("tokenizer.json");')
            self.assertEqual(embedded_assets(source),{str(asset):sha(asset)})
            source.with_suffix('.linkage.json').write_text(json.dumps({'completeDomainSourceBindings':True,
                'sourceSha256':sha(source),'frozenTemplateAndGenerationSourceLinked':True,
                'checkpointConfigSha256':'fixture','generationOptions':{}}))
            target=root/'build'
            def mutate(*args,**kwargs):
                (target/'Cargo.lock').write_text('test-only lock');asset.write_bytes(b'changed tokenizer')
            with patch('qwen_build_complete_executable.subprocess.run',side_effect=mutate):
                with self.assertRaisesRegex(ValueError,'changed during compilation'):build(source,target)
            self.assertFalse((target/'executable-build-report.json').exists())
            provenance=json.loads((target/'build-provenance.json').read_text())
            self.assertIn(str(asset),provenance['fixedFiles'])
            source.write_text('static WEIGHTS:&[u8]=include_bytes!(concat!("weights", ".bin"));')
            with self.assertRaisesRegex(ValueError,'explicit literal'):embedded_assets(source)

    def test_incomplete_or_changed_linkage_rejected_before_cargo(self):
        with tempfile.TemporaryDirectory() as root:
            source=Path(root)/'owner.rs';source.write_text('fn main(){}')
            report=source.with_suffix('.linkage.json')
            for value in ({},{'completeDomainSourceBindings':True,'sourceSha256':sha(source)},
                          {'completeDomainSourceBindings':True,'sourceSha256':'changed','frozenTemplateAndGenerationSourceLinked':True}):
                report.write_text(json.dumps(value))
                with patch('qwen_build_complete_executable.subprocess.run') as cargo:
                    with self.assertRaises(ValueError):build(source,Path(root)/'build')
                    cargo.assert_not_called()

    def test_embedded_constants_mutated_during_build_are_not_admitted(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'owner.rs';source.write_text('fixture source');constants=root/'pool.bin';constants.write_bytes(b'1234')
            linkage={'completeDomainSourceBindings':True,'sourceSha256':sha(source),'frozenTemplateAndGenerationSourceLinked':True,
                'checkpointConfigSha256':'fixture','generationOptions':{},'sharedCompiledConstantBufferLinked':True,
                'sharedCompiledConstantBufferPath':str(constants),'sharedCompiledConstantBufferSha256':sha(constants)}
            source.with_suffix('.linkage.json').write_text(json.dumps(linkage));target=root/'build'
            def mutate(command,**kwargs):
                (target/'Cargo.lock').write_text('fixture lock');constants.write_bytes(b'changed')
            with patch('qwen_build_complete_executable.subprocess.run',side_effect=mutate):
                with self.assertRaisesRegex(ValueError,'changed during compilation'):build(source,target)
            self.assertFalse((target/'executable-build-report.json').exists())

    def test_source_mutated_during_cargo_is_not_admitted(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);source=root/'owner.rs';source.write_text('original source')
            source.with_suffix('.linkage.json').write_text(json.dumps({'completeDomainSourceBindings':True,'sourceSha256':sha(source),'frozenTemplateAndGenerationSourceLinked':True,'checkpointConfigSha256':'fixture','generationOptions':{'seed':42}}))
            directory=root/'build';directory.mkdir();(directory/'Cargo.lock').write_text('locked fixture')
            def mutate(*args,**kwargs):source.write_text('changed during compilation')
            with patch('qwen_build_complete_executable.subprocess.run',side_effect=mutate):
                with self.assertRaisesRegex(ValueError,'changed during compilation'):build(source,directory)
            self.assertFalse((directory/'executable-build-report.json').exists())
            self.assertEqual(source.read_text(),'changed during compilation')

    def test_joint_and_independent_harness_preserves_output_bits(self):
        import subprocess,struct
        fixture="mod qwen_complete {pub fn predict_all(input:&[f32])->Result<Vec<f32>,()>{assert_eq!(input,[1.0]);Ok(vec![f32::from_bits(0x80000000),f32::from_bits(0x7fc12345)])}pub fn predict_logit(input:&[f32],row:usize)->Result<f32,()>{Ok(predict_all(input)?[row])}}"
        with tempfile.TemporaryDirectory() as root:
            source=Path(root)/'validation.rs';source.write_text(fixture+VALIDATION_ENTRY)
            binary=Path(root)/'validation'
            subprocess.run(['rustc','--edition=2021',str(source),'-o',str(binary)],capture_output=True,check=True)
            result=subprocess.run([str(binary)],input=struct.pack('<f',1.0),capture_output=True,check=True)
            self.assertEqual(result.stdout,struct.pack('<4I',0x80000000,0x7fc12345,0x80000000,0x7fc12345))

    def test_build_failure_never_publishes_executable_report(self):
        import subprocess
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);source=root/'owner.rs';source.write_text('fn main(){missing_sampler()}')
            source.with_suffix('.linkage.json').write_text(json.dumps({'completeDomainSourceBindings':True,'sourceSha256':sha(source),'frozenTemplateAndGenerationSourceLinked':True,'checkpointConfigSha256':'fixture','generationOptions':{'seed':42}}))
            directory=root/'build';directory.mkdir();(directory/'Cargo.lock').write_text('locked fixture')
            with patch('qwen_build_complete_executable.subprocess.run',side_effect=subprocess.CalledProcessError(1,['cargo'])) as cargo:
                with self.assertRaises(subprocess.CalledProcessError):build(source,directory)
                self.assertIn('--locked',cargo.call_args.args[0])
            self.assertFalse((directory/'executable-build-report.json').exists())
            self.assertEqual((directory/'Cargo.lock').read_text(),'locked fixture')

if __name__=='__main__':unittest.main()

import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from qwen_build_complete_executable import sha
from qwen_validate_complete_chat import validate,chat_metrics

class WholeChatValidationTests(unittest.TestCase):
    def test_generation_metrics_scope_and_invalid_records(self):
        value=chat_metrics('QWEN_CHAT_METRICS|10|3|2|0.1|2|2.5|4|7\n')
        self.assertEqual(value['prefillTokensPerSecond'],5)
        self.assertEqual(value['subsequentSampledTokensPerSecond'],0.5)
        self.assertEqual(value['emittedTokens'],2)
        for log in ('','QWEN_CHAT_METRICS|10|3|2|0|nan|0|0|0',
                    'QWEN_CHAT_METRICS|10|1|2|0|1|1|0|2',
                    'QWEN_CHAT_METRICS|10|0|0|0|1|0|0|2'):
            with self.assertRaises(ValueError):chat_metrics(log)
    def test_complete_process_comparison_and_divergence(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source.rs';source.write_text('fixture');lock=root/'Cargo.lock';lock.write_text('fixture')
            binary=root/'binary';binary.write_bytes(b'fixture')
            provenance=root/'build-provenance.json';provenance.write_text(json.dumps({'source':str(source),'fixedFiles':{}}))
            built={'buildProvenanceSha256':sha(provenance),'sourceSha256':sha(source),'dependencyLockSha256':sha(lock),
                'binary':str(binary),'binarySha256':sha(binary),'checkpointConfigSha256':'fixture','generationOptions':{'seed':42}}
            (root/'executable-build-report.json').write_text(json.dumps(built))
            reference=root/'reference.json';reference.write_text(json.dumps([{'input':'Olá','output':'ação'}]))
            metadata={'referenceSha256':sha(reference),'checkpointConfigSha256':'fixture','generationOptions':{'seed':42},
                'scope':'original complete model text-to-text','gatedDeltaPackedEffective':False,'backend':'MLX Metal','architecture':'applegpu_g15s'}
            reference.with_suffix('.metadata.json').write_text(json.dumps(metadata))
            output=root/'output';output.mkdir();(output/'case-0.log').write_text('QWEN_CHAT_METRICS|10|3|2|0.1|2|2.5|4|7\n')
            with patch('qwen_validate_complete_chat.measured_run',return_value=('ação'.encode(),{'exitCode':0})) as run:
                report=validate(root,reference,root/'output');self.assertTrue(report['corpusTextFlowParity'])
                self.assertEqual(run.call_args.kwargs['data'],'Olá'.encode());self.assertEqual(run.call_args.args[0],[str(binary.resolve())])
            with patch('qwen_validate_complete_chat.measured_run',return_value=(b'wrong',{'exitCode':0})):
                with self.assertRaisesRegex(ValueError,'Whole-chat divergence'):validate(root,reference,root/'output')
            self.assertFalse(json.loads((root/'output/result.json').read_text())['corpusTextFlowParity'])
            metadata['generationOptions']={'seed':43};reference.with_suffix('.metadata.json').write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError,'identical fixed options'):validate(root,reference,root/'output')

if __name__=='__main__':unittest.main()

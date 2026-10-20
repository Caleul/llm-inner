import unittest
import json,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from qwen_validate_complete_executable import compare_words,reference_metadata,sha

class CompleteComparisonTests(unittest.TestCase):
    def test_verified_direct_model_capture_reused_without_fabricated_crosscheck(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);reference=root/'reference.npz';source=root/'model.py'
            source.write_text('test-only pinned model source')
            np.savez(reference,inputF32=np.zeros((1,5120),dtype=np.float32),expected=np.zeros((1,248320),dtype=np.uint16))
            meta={'scope':'Actual entire loaded Qwen3.8-27B Q4 Model __call__, original embedding inputs, one position',
                'layers':64,'coordinates':248320,'cases':1,'dtype':'BF16',
                'backend':'MLX Metal actual loaded Model __call__, cache=None','gatedDeltaPackedEffective':False,
                'mlxVersion':'test','mlxLmVersion':'test','referenceSha256':sha(reference),
                'referenceSources':{name:{'path':str(source),'sha256':sha(source)} for name in
                    ('mlx_lm.models.gated_delta','mlx_lm.models.qwen3_5')}}
            metadata=reference.with_suffix('.json');metadata.write_text(json.dumps(meta));original=metadata.read_bytes()
            with patch('importlib.metadata.version',return_value='test'):
                result,direct=reference_metadata(reference)
                self.assertTrue(direct);self.assertEqual(result['positions'],1)
                self.assertNotIn('originalModelCallCrosscheck',result)
                self.assertEqual(metadata.read_bytes(),original)
                source.write_text('changed')
                with self.assertRaisesRegex(ValueError,'implementation changed'):reference_metadata(reference)
            with patch('importlib.metadata.version',return_value='different'):
                with self.assertRaisesRegex(ValueError,'package compatibility'):reference_metadata(reference)

    def test_both_interfaces_are_compared_to_reference_bits(self):
        reference=np.array([0x80000000,0x7fc12345,0x3f800000],dtype='<u4')
        actual=np.tile(reference,2)
        report=compare_words(actual.tobytes(),reference)
        self.assertEqual(report['jointDivergences'],0);self.assertEqual(report['independentDivergences'],0)
        self.assertEqual(report['jointDivergenceWords'],[])
        self.assertEqual(report['independentDivergenceWords'],[])
        self.assertEqual(report['jointIndependentDivergences'],0)
        actual[0]=0;actual[4]=0x7fc12346
        report=compare_words(actual.tobytes(),reference)
        self.assertEqual(report['firstJointDivergences'],[0])
        self.assertEqual(report['firstIndependentDivergences'],[1])
        self.assertEqual(report['jointDivergences'],1);self.assertEqual(report['independentDivergences'],1)
        self.assertEqual(report['jointDivergenceWords'],[{'logit':0,'expectedWord':'80000000','actualWord':'00000000'}])
        self.assertEqual(report['independentDivergenceWords'],[{'logit':1,'expectedWord':'7fc12345','actualWord':'7fc12346'}])
        self.assertEqual(report['jointIndependentDivergences'],2)
        with self.assertRaises(ValueError):compare_words(reference.tobytes(),reference)
        with self.assertRaises(ValueError):compare_words(b'',np.array([],dtype='<u4'))

if __name__=='__main__':unittest.main()

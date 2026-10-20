"""Reject performance claims when measured all-logit contracts differ."""
import hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
from qwen_compare_context_model_metrics import compare


class CompleteContextMetricsTest(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.compiled=Path(temporary.name)/'compiled';self.native=Path(temporary.name)/'native';self.compiled.mkdir();self.native.mkdir()
        self.x=np.zeros((1,13*5120),dtype=np.float32);self.y=self.x.copy()
        self.words=np.broadcast_to(np.arange(248320,dtype=np.uint32),(2,248320)).copy();self.original=self.words.reshape(1,2,248320).copy()
        common={'positions':13,'decoderLayers':64,'cases':1,'repeats':2,'vocabulary':248320,'referenceSha256':'reference','checkpointConfigSha256':'config','inputF32WordsSha256':hashlib.sha256(self.x.view(np.uint32).tobytes()).hexdigest(),'referenceSources':{'native':'pinned'},'divergences':0}
        self.c={**common,'traceBoundaries':False,'forwardSeconds':[1,2],'binaryBytes':17,'binarySha256':'binary','run':{}}
        self.r={**common,'gatedDeltaPackedEffective':False,'forwardSeconds':[[.5,1]],'mlxMemory':{}}
        self.save()
    def save(self):
        (self.compiled/'result.json').write_text(json.dumps(self.c));(self.native/'result.json').write_text(json.dumps(self.r));(self.native/'process-metrics.json').write_text('{}')
        np.savez(self.compiled/'actual.npz',inputF32=self.x,actualF32Words=self.words,expectedF32Words=self.words)
        np.savez(self.native/'actual.npz',inputF32=self.y,actualF32Words=self.original)
    def test_all_output_words_and_matching_warm_forwards(self):
        result=compare(self.compiled,self.native);self.assertEqual(result['comparisons'],496640);self.assertEqual(result['compiledOverNativeMedianRatio'],2);self.assertFalse(result['fullContextDomainAdmitted'])
    def test_false_zero_report_cannot_hide_last_logit_difference(self):
        self.original[0,1,-1]^=1;self.save()
        with self.assertRaisesRegex(ValueError,'output word'):compare(self.compiled,self.native)
    def test_signed_zero_input_difference_is_rejected(self):
        self.y[0,0]=-0.0;self.save()
        with self.assertRaisesRegex(ValueError,'input words differ'):compare(self.compiled,self.native)
    def test_trace_overhead_cannot_be_compared_as_untraced_model(self):
        self.c['traceBoundaries']=True;self.save()
        with self.assertRaisesRegex(ValueError,'Untraced'):compare(self.compiled,self.native)
    def test_matching_reports_cannot_hide_partial_decoder(self):
        self.c['decoderLayers']=8;self.r['decoderLayers']=8;self.save()
        with self.assertRaisesRegex(ValueError,'all-logit'):compare(self.compiled,self.native)

if __name__=='__main__':unittest.main()

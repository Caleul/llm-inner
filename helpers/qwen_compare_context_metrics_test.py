"""Benchmark claims require actual equal inputs and output words."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from qwen_compare_context_metrics import compare


class ContextMetricsTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.c=self.root/'compiled';self.r=self.root/'native'
        self.c.mkdir();self.r.mkdir()
        self.x=np.zeros((3,10240),dtype=np.float32);self.gold=np.arange(30720,dtype=np.uint16).reshape(3,10240)
        self.actual=np.broadcast_to(self.gold.astype(np.uint32)<<16,(2,3,10240)).copy()
        common={'positions':2,'layer':0,'prefixLayers':None,'cases':3,'repeats':2,'referenceSources':{'native':{'sha256':'pinned'}}}
        self.cm={**common,'divergences':0,'forwardSeconds':[1,2,3,4,5,6],'binaryBytes':17,'binarySha256':'compiled','run':{}}
        self.rm={**common,'gatedDeltaPackedEffective':False,'nativeHostWithF32WordsSeconds':[.5,1,1.5,2,2.5,3],'mlxMemory':{}}
        self.save()
    def save(self):
        (self.c/'result.json').write_text(json.dumps(self.cm));(self.r/'reference.json').write_text(json.dumps(self.rm));(self.r/'process-metrics.json').write_text('{}')
        np.savez(self.c/'actual.npz',inputF32=self.x,actualF32Words=self.actual)
        np.savez(self.r/'reference.npz',inputF32=self.x,expected=self.gold)
    def test_complete_words_and_separate_warmup(self):
        report=compare(self.c,self.r)
        self.assertEqual(report['compiledOverNativeMedianRatio'],2)
        self.assertEqual(report['comparisons'],61440)
        self.assertFalse(report['wholeModelAdmitted'])
    def test_zero_report_does_not_hide_changed_output_word(self):
        self.actual[0,0,0]^=1;self.save()
        with self.assertRaisesRegex(ValueError,'output words'):compare(self.c,self.r)
    def test_signed_zero_input_difference_is_not_equal(self):
        changed=self.x.copy();changed[0,0]=-0.0
        np.savez(self.c/'actual.npz',inputF32=changed,actualF32Words=self.actual)
        with self.assertRaisesRegex(ValueError,'inputs differ'):compare(self.c,self.r)
    def test_reference_backend_cannot_change(self):
        self.rm['gatedDeltaPackedEffective']=True;self.save()
        with self.assertRaisesRegex(ValueError,'backend'):compare(self.c,self.r)


if __name__=='__main__':unittest.main()

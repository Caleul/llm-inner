import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from qwen_compare_forward_metrics import compare


class ForwardComparisonTests(unittest.TestCase):
    def fixture(self,directory):
        c=directory/'compiled';r=directory/'reference';c.mkdir();r.mkdir()
        x=np.zeros((3,5120),dtype=np.float32)
        words=np.tile(np.arange(248320,dtype=np.uint32).astype(np.uint16),(3,1))
        np.savez(c/'actual.npz',inputF32=x,actualF32Words=words.astype(np.uint32)<<16)
        np.savez(r/'reference.npz',inputF32=x,expected=words)
        cm={'divergences':0,'comparisonBits':32,'nonBf16OutputWords':0,'forwardSeconds':[9.,2.,2.],'metrics':{},'binaryBytes':1,'binarySha256':'fixture'}
        rm={'gatedDeltaPackedEffective':False,'nativeHostOutputSeconds':[3.,1.,1.],'mlxMemory':{},'referenceSources':{},'corpusSha256':'fixture'}
        (c/'result.json').write_text(json.dumps(cm));(r/'reference.json').write_text(json.dumps(rm))
        return c,r,x,words

    def test_compares_warm_outputs_and_keeps_memory_scopes_separate(self):
        with tempfile.TemporaryDirectory() as t:
            c,r,_,_=self.fixture(Path(t));report=compare(c,r,1)
            self.assertEqual(report['comparisons'],3*248320)
            self.assertEqual(report['compiledOverNativeMedianRatio'],2.)
            self.assertEqual(report['compiledWarm']['count'],2)
            self.assertFalse(report['memoryComparable'])
            self.assertFalse(report['wholeContextAdmitted'])

    def test_signed_zero_input_difference_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            c,r,x,words=self.fixture(Path(t));x.view(np.uint32)[0,0]=0x80000000
            np.savez(c/'actual.npz',inputF32=x,actualF32Words=words.astype(np.uint32)<<16)
            with self.assertRaisesRegex(ValueError,'input sequences differ'):compare(c,r,1)

    def test_reported_parity_does_not_replace_actual_word_comparison(self):
        with tempfile.TemporaryDirectory() as t:
            c,r,x,words=self.fixture(Path(t));actual=words.astype(np.uint32)<<16;actual[1,170001]^=1
            np.savez(c/'actual.npz',inputF32=x,actualF32Words=actual)
            with self.assertRaisesRegex(ValueError,'output words must match'):compare(c,r,1)


if __name__=='__main__':unittest.main()

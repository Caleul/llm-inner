import unittest
import numpy as np
from qwen_gguf_logit_values import compare,VOCABULARY

class ValueCriterionTests(unittest.TestCase):
    def test_all_coordinates_and_fixed_tolerance(self):
        ref=np.zeros(VOCABULARY,dtype=np.float32);ref[-1]=10
        actual=ref.copy();actual[0]=9e-5;actual[-1]+=1e-3
        self.assertTrue(compare(actual,ref)['accepted'])
        actual[-2]=2e-4
        result=compare(actual,ref)
        self.assertEqual(result['comparisons'],VOCABULARY)
        self.assertEqual(result['divergences'],1)
        self.assertEqual(result['firstDivergences'][0]['logit'],VOCABULARY-2)
        self.assertFalse(result['fullContextDomainAdmitted'])

    def test_nonfinite_and_partial_output_rejected(self):
        ref=np.zeros(VOCABULARY,dtype=np.float32);actual=ref.copy();actual[4]=np.nan
        result=compare(actual,ref);self.assertFalse(result['accepted'])
        self.assertTrue(result['firstDivergences'][0]['nonfiniteActual'])
        with self.assertRaises(ValueError):compare(ref[:-1],ref[:-1])
        with self.assertRaises(ValueError):compare(ref,actual)

if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from qwen_benchmark_cases import select


class BenchmarkCasesTests(unittest.TestCase):
    def test_selection_preserves_input_and_reference_word_order(self):
        x=np.arange(12,dtype=np.uint32).reshape(3,4);gold=x+100
        a,b,scope=select(x,gold,[2,0])
        np.testing.assert_array_equal(a,x[[2,0]]);np.testing.assert_array_equal(b,gold[[2,0]])
        self.assertEqual(scope['selectedCaseIndices'],[2,0]);self.assertTrue(scope['sampledPerformanceCorpus'])

    def test_empty_duplicate_negative_and_nonexistent_cases_rejected(self):
        x=np.zeros((3,4))
        for indices in ([],[1,1],[-1],[3],[True]):
            with self.subTest(indices=indices),self.assertRaises(ValueError):select(x,x,indices)

    def test_default_is_complete_corpus(self):
        x=np.ones((3,4));_,_,scope=select(x,x,None)
        self.assertEqual(scope['selectedCaseIndices'],[0,1,2]);self.assertFalse(scope['sampledPerformanceCorpus'])


if __name__=='__main__':unittest.main()

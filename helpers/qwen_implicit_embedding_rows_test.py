import unittest
from qwen_structural_inputs import ScalarInputs,EmbeddingRows

class ImplicitEmbeddingRowsTests(unittest.TestCase):
    def test_entire_context_geometry_without_materialization(self):
        n=262143;width=5120
        rows=EmbeddingRows(ScalarInputs(1,n*width),n,width)
        self.assertEqual(len(rows),n)
        self.assertEqual(rows[0][0],'X1')
        self.assertEqual(rows[-1][-1],'X'+str(n*width))
        self.assertEqual(rows[n-1][0],'X'+str((n-1)*width+1))
        for invalid in (n,-n-1):
            with self.assertRaises(IndexError):rows[invalid]
        with self.assertRaises(ValueError):rows[:]
        with self.assertRaises(ValueError):EmbeddingRows(ScalarInputs(1,64),2,64)

    def test_each_small_binding_is_identical_to_explicit_original_input(self):
        for n in (1,2,13):
            inputs=ScalarInputs(1,n*64);rows=EmbeddingRows(inputs,n,64)
            self.assertEqual(tuple(tuple(row) for row in rows),tuple(tuple(inputs[p*64+d] for d in range(64)) for p in range(n)))

if __name__=='__main__':unittest.main()

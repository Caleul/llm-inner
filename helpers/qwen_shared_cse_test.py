import unittest
from direct_sympy_scalar import ScalarProgram
from qwen_shared_cse import share

class SharingTests(unittest.TestCase):
 def test_alias_substitution_reveals_identical_calculation(self):
  p=ScalarProgram(('X1','X2'),(('X3','R32(X1+X2)'),('X4','X3'),('X5','R32(X1+X2)'),('X6','RBF16(X4)'),('X7','RBF16(X5)')),('X6','X7'))
  q,r=share(p);self.assertEqual(q.outputs,('X6','X6'));self.assertEqual(len(q.definitions),2);self.assertEqual(r['identicalProducerCalculationsEliminated'],2)
 def test_addition_order_and_rounding_do_not_merge(self):
  p=ScalarProgram(('X1','X2','X3'),(('X4','R32(R32(X1+X2)+X3)'),('X5','R32(X1+R32(X2+X3))'),('X6','RBF16(X4)')),('X4','X5','X6'))
  q,r=share(p);self.assertEqual(len(q.definitions),3);self.assertEqual(r['identicalProducerCalculationsEliminated'],0)
 def test_impure_or_uncertified_calls_refused(self):
  with self.assertRaises(ValueError):share(ScalarProgram(('X1',),(('X2','ReadState(X1)'),),('X2',)))
 def test_future_dependency_refused(self):
  with self.assertRaises(ValueError):share(ScalarProgram(('X1',),(('X2','R32(X3+X1)'),('X3','R32(X1)')),('X2',)))
if __name__=='__main__':unittest.main()

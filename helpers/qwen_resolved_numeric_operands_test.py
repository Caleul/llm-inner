import unittest
from direct_sympy_strings import syntax
from qwen_structural_compiler import StructuralCompiler,restore,fingerprint

class ResolvedNumericOperandsTests(unittest.TestCase):
    def test_typed_results_identical_to_existing_substitution_path(self):
        expressions=['R32(X1)','RBF16(X1)','FMA32(X1,X2,X3)','Max32(X1,X2)',
                     'FastExp2_32(X1)','FMA32(X1,0.0,X2)','R32(0.0)',
                     'MMA8BF16('+','.join(['X1']*17+['3.0','5.0'])+')',
                     'RBF16(R32(X1+X2))','Piecewise((R32(X1),X2<0.0),(R32(X3),True))']
        for expression in expressions:
            with self.subTest(expression=expression):
                baseline=StructuralCompiler(('X1','X2','X3'));baseline._resolved_numeric_operands=False
                candidate=StructuralCompiler(('X1','X2','X3'))
                node=restore(syntax(expression))
                self.assertEqual(fingerprint(candidate.compile(node)),fingerprint(baseline.compile(node)))
                self.assertTrue(any(event['pass']=='factor-simplify-condition-fixed-point' for event in candidate.events))
    def test_external_operand_is_not_admitted_by_direct_path(self):
        with self.assertRaisesRegex(ValueError,'External activation'):
            StructuralCompiler(('X1',)).compile(restore(syntax('FMA32(X1,X2,1.0)')))

if __name__=='__main__':unittest.main()

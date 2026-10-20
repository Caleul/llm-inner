import ast
from fractions import Fraction
import struct
import unittest

from direct_sympy_strings import Domain
from qwen_structural_compiler import bridge,literal
from qwen_structural_pairs import compose


def x(name):return {'kind':'input','dtype':'f64','name':name}
def binary(operator,left,right):return {'kind':'binary','dtype':'f64','operator':operator,'args':[left,right]}


class StructuralPairsTests(unittest.TestCase):
    def test_balanced_composition_removes_all_ports_and_factors_certified_expression(self):
        blocks=[{'inputs':('X1',),'outputs':[binary('add',x('X1'),literal(2))]},
            {'inputs':('X2',),'outputs':[binary('add',x('X2'),x('X2'))]},
            {'inputs':('X3',),'outputs':[binary('add',x('X3'),literal(3))]},
            {'inputs':('X4',),'outputs':[binary('mul',x('X4'),literal(2))]}]
        document=compose(blocks,domains={'X1':Domain(Fraction(1),Fraction(4),0,True)})
        self.assertEqual(document['compositionDepth'],2)
        pairs=[wave for wave in document['compositionWaves'] if wave['pass']=='pair']
        self.assertEqual([(pair['depth'],pair['pair']) for pair in pairs],[(0,0),(0,1),(1,0)])
        node=bridge(document['outputs'][0])
        self.assertEqual({item.id for item in ast.walk(node) if isinstance(item,ast.Name)},{'X1'})
        code=compile(ast.fix_missing_locations(ast.Expression(node)),'<pairs>','eval')
        for value in range(1,5):self.assertEqual(eval(code,{'__builtins__':{}},{'X1':value}),4*value+14)

    def test_pairwise_ieee_order_retains_cancellation_and_signed_zero(self):
        blocks=[{'inputs':('X1',),'outputs':[binary('add',x('X1'),literal(2**53))]},
            {'inputs':('X2',),'outputs':[binary('sub',x('X2'),literal(2**53)),literal(-0.0)]}]
        result=compose(blocks)
        node=bridge(result['outputs'][0]);code=compile(ast.fix_missing_locations(ast.Expression(node)),'<ieee>','eval')
        self.assertEqual(eval(code,{'__builtins__':{}},{'X1':1.0}),0.0)
        self.assertEqual(result['outputs'][1]['bits'],struct.pack('>d',-0.0).hex())


if __name__=='__main__':unittest.main()

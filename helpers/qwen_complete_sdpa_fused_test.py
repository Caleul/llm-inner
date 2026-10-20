"""Native fragment order and compiler grammar; no full-model parity evidence."""
import struct
import unittest
from qwen_complete_sdpa_fused import row_reduce,lower
from qwen_structural_compiler import restore,StructuralCompiler
from direct_sympy_strings import syntax
from qwen_structural_metal import emit_lines

class FusedAttentionTests(unittest.TestCase):
    def test_fragment_lane_sum_order_remains_distinct(self):
        class Builder:
            def add(self,a,b):return (a,b)
        values=list(range(16))
        result=row_reduce(Builder(),values,'initial',0,'sum')
        self.assertEqual(result,(('initial',(((0,1),(2,3)),((4,5),(6,7)))),(((8,9),(10,11)),((12,13),(14,15)))))
        alternate=row_reduce(Builder(),values,'initial',1,'sum')
        self.assertNotEqual(result,alternate)
        for args in ((values[:8],0,0,'sum'),(values,0,4,'sum')):
            with self.assertRaises(ValueError):row_reduce(Builder(),*args)
    def test_fused_exp_and_max_survive_incremental_compilation(self):
        expression=restore(syntax('FastExp2_32(R32(X1-Max32(X1,0.0)))'))
        result=StructuralCompiler(('X1',)).compile(expression)
        source='\n'.join(emit_lines({'inputs':['X1'],'definitions':[],'outputs':[result],'provenance':{'dtype':'BF16'}},2048))
        self.assertIn('metal::max',source)
        self.assertIn('metal::fast::exp2',source)
    def test_outside_native_fused_domain_rejected_before_input_access(self):
        for n in (1,2047,262144):
            with self.assertRaises(ValueError):lower(None,[None]*n,[],[],query_heads=24,kv_heads=4,head_width=256,scale=.0625,causal=True)

if __name__=='__main__':unittest.main()

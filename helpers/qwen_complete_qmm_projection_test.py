"""QMM compiler contract regression, not model parity."""
import unittest
from direct_sympy_strings import syntax
from qwen_structural_compiler import restore,bridge
from qwen_structural_metal import emit_lines
from qwen_complete_qmm_projection import reduce_partitions

class QMMContractTests(unittest.TestCase):
    def expression(self,coordinates='3.0,5.0'):
        return 'MMA8F32('+','.join(['0.0']+['X1']*16)+','+coordinates+')'
    def test_native_boundary_keeps_fixed_coordinates_and_native_mma_at_emission(self):
        node=restore(syntax(self.expression()));bridge(node)
        self.assertEqual(len(node['args']),19)
        document={'inputs':['X1'],'definitions':[],'outputs':[node],'provenance':{'dtype':'BF16'}}
        source='\n'.join(emit_lines(document,13))
        self.assertIn('simdgroup_multiply_accumulate',source)
        self.assertIn('simd_shuffle',source)
        self.assertIn('if(lane==0u)output[0]',source)
        self.assertNotIn('for(',source)
        for coordinates in ('X1,0.0','8.0,0.0','0.5,0.0'):
            with self.assertRaises(ValueError):bridge(restore(syntax(self.expression(coordinates))))
    def test_native_boundary_survives_automatic_store_passes(self):
        import tempfile,json
        from pathlib import Path
        from qwen_compile_store import CompileStore
        with tempfile.TemporaryDirectory() as directory:
            with CompileStore(Path(directory)/'compiler.sqlite',('X1',),{'dtype':'BF16','fixedContext':13}) as store:
                result=store.intern(syntax(self.expression()))
                self.assertTrue(store.resolved(result))
                node=json.loads(store.db.execute('SELECT structured FROM producers ORDER BY id DESC LIMIT 1').fetchone()[0])
                self.assertEqual(node['operator'],'MMA8F32')
                self.assertEqual(len(node['args']),19)

    def test_fused_mma_preserves_bf16_operand_types_through_automatic_passes(self):
        import tempfile
        from pathlib import Path
        from qwen_compile_store import CompileStore
        for operator in ('MMA8BF16','MMA8F32BF16'):
            expression=self.expression().replace('MMA8F32',operator)
            with tempfile.TemporaryDirectory() as directory:
                with CompileStore(Path(directory)/'compiler.sqlite',('X1',),{'dtype':'BF16'}) as store:
                    self.assertTrue(store.resolved(store.intern(syntax(expression))))
            source='\n'.join(emit_lines({'inputs':['X1'],'definitions':[],'outputs':[restore(syntax(expression))],'provenance':{'dtype':'BF16'}},2048))
            self.assertIn('simdgroup_matrix<bfloat,8,8>',source)
            self.assertIn('bfloat(',source)
            self.assertIn('simdgroup_multiply_accumulate',source)

    def test_native_dot4_reaches_store_and_metal_without_scalar_reassociation(self):
        import tempfile,json
        from pathlib import Path
        from qwen_compile_store import CompileStore
        expression='Dot4F32('+','.join(['X1']*8)+')'
        with tempfile.TemporaryDirectory() as directory:
            with CompileStore(Path(directory)/'compiler.sqlite',('X1',),{'dtype':'BF16'}) as store:
                result=store.intern(syntax(expression))
                self.assertTrue(store.resolved(result))
        source='\n'.join(emit_lines({'inputs':['X1'],'definitions':[],'outputs':[restore(syntax(expression))],'provenance':{'dtype':'BF16'}},6))
        self.assertIn('metal::dot(float4(',source)
        self.assertNotIn('metal::fma',source)

    def test_small_partition_reduction_retains_operand_order_and_bf16_boundaries(self):
        class Builder:
            def operation(self,template,*operands):return (template,operands)
        result=reduce_partitions(Builder(),['A','B'])
        template,args=result
        self.assertEqual(template,'RBF16(R32(X999999900+X999999901))')
        self.assertEqual(args[0][1],('B','0.0'))
        self.assertEqual(args[1][1],('A','0.0'))
        self.assertEqual(reduce_partitions(Builder(),['A']),'A')

if __name__=='__main__':unittest.main()

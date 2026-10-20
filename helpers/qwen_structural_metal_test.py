import unittest
from direct_sympy_strings import syntax
from qwen_structural_compiler import restore
from qwen_structural_metal import emit_lines


class MetalEmissionTests(unittest.TestCase):
    def test_exact_constant_ratios_and_signed_zero_emit_without_f64_runtime(self):
        source='\n'.join(emit_lines(self.document('FMA32(X1,129.0/128.0,(-0.0)/2.0)'),1))
        self.assertIn('0x3f810000u',source)
        self.assertIn('0x80000000u',source)
        for expression in ('FMA32(X1,1.0/3.0,0.0)','FMA32(X1,X1/2.0,0.0)'):
            with self.assertRaises(ValueError):list(emit_lines(self.document(expression),1))

    def document(self,expression):
        return {'inputs':['X1'],'definitions':[],
                'outputs':[restore(syntax(expression))],'provenance':{'dtype':'BF16'}}

    def test_independent_closures_inline_native_boundaries(self):
        document=self.document('X3')
        first=restore(syntax('R32(X1*2.0)'))
        second=restore(syntax('RBF16(FMA32(X2,3.0,1.0))'))
        second['args'][0]['args'][0]['kind']='local'
        document['definitions']=[{'name':'X2','expression':first},{'name':'X3','expression':second}]
        document['outputs'][0]['kind']='local'
        source='\n'.join(emit_lines(document,17))
        for name in ('qwen_N17_all','qwen_N17_logit_0'):
            body=source[source.index('kernel void '+name):]
            body=body[:body.index('\n}')]
            self.assertIn('float v2=',body)
            self.assertIn('float v3=',body)
            self.assertIn('metal::fma',body)
            self.assertNotIn('for(',body)
            self.assertNotIn('while(',body)
        self.assertEqual(source.count('metal::fma'),2)

    def test_ordered_numeric_branch_keeps_math_inside_selected_arm(self):
        source='\n'.join(emit_lines(self.document('Piecewise((Exp32(X1), X1 < 0.0), (FastExp32(X1), True))'),1))
        joint=source[source.index('kernel void qwen_N1_all'):source.index('kernel void qwen_N1_logit_0')]
        self.assertLess(joint.index('if('),joint.index('metal::precise::exp'))
        self.assertLess(joint.index('else{'),joint.index('metal::fast::exp'))
        self.assertEqual(joint.count('{'),joint.count('}'))

    def test_unrounded_f64_and_external_producers_fail_closed(self):
        for expression in ('X1+1.0','R32(X1+1e-6)','R32(X500+1.0)'):
            with self.assertRaises(ValueError):list(emit_lines(self.document(expression),1))

    def test_explicit_epsilon_cast_precedes_f32_sum(self):
        source='\n'.join(emit_lines(self.document('RMSRSqrt32(R32(X1+R32(1e-6)))'),1))
        # Native float argument bits, not an implicit F64-to-F32 operand.
        self.assertIn('0x358637bdu',source)
        self.assertIn('metal::precise::rsqrt',source)
        self.assertNotIn('1e-6',source)

    def test_fixed_domain_and_embedding_provenance_required(self):
        for positions in (0,262144,True):
            with self.assertRaises(ValueError):list(emit_lines(self.document('X1'),positions))
        document=self.document('X1');document['provenance']['dtype']='F32'
        with self.assertRaises(ValueError):list(emit_lines(document,1))


class StreamingMetalEmissionTests(unittest.TestCase):
    def test_streamed_store_matches_memory_emission_and_preserves_state(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from direct_sympy_scalar import ScalarProgram
        from qwen_compile_store import CompileStore
        from qwen_structural_metal import write_from_store
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);db=root/'compiler.sqlite';path=root/'model.metal'
            with CompileStore(db,('X1',),{'dtype':'BF16','fixedContext':1}) as store:
                outputs=store.append('fixture',ScalarProgram(('X1',),(('X2','R32(X1*2.0)'),('X3','RBF16(FMA32(X2,3.0,1.0))')),('X3',)))
            digest=hashlib.sha256(db.read_bytes()).hexdigest()
            result=write_from_store(db,outputs,path,1)
            self.assertEqual(result['entries'],2)
            self.assertEqual(result['emittedProducerOccurrences'],4)
            self.assertIn('qwen_N1_logit_0',path.read_text())
            self.assertEqual(hashlib.sha256(db.read_bytes()).hexdigest(),digest)
            with self.assertRaisesRegex(ValueError,'provenance'):write_from_store(db,outputs,root/'wrong.metal',2)


class CompleteEmissionIntegrationTests(unittest.TestCase):
    def test_whole_closure_export_to_joint_and_independent_metal(self):
        import tempfile
        from pathlib import Path
        from direct_sympy_scalar import ScalarProgram
        from qwen_compile_store import CompileStore
        from qwen_stream_store_export import export_closure
        from qwen_complete_metal_emission import emit_complete_context,output_interface
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);database=root/'compiler.sqlite';descriptor=root/'complete-model.json'
            with CompileStore(database,('X1',),{'dtype':'BF16','fixedContext':1}) as store:
                outputs=store.append('whole-fixture',ScalarProgram(('X1',),(('X2','RBF16(FMA32(X1,3.0,1.0))'),),('X2',)))
            export_closure(database,outputs,descriptor)
            self.assertEqual(output_interface(descriptor),list(outputs))
            report=emit_complete_context(descriptor,{'fixedContext':1,'allDecoderLayersResolved':True,'logits':1,'sharedHeadInputFrontier':list(outputs),'provenance':{'checkpointConfigSha256':'fixture'}},root,1)
            self.assertEqual(report['independentFunctions'],1)
            self.assertGreater(report['emittedNumericLiteralOccurrences'],0)
            self.assertEqual(report['sharedConstantsBuffer']['bytes'],8)
            self.assertTrue(report['sharedClosedProducerFunctionEmitted'])
            self.assertEqual(report['sharedFrontierScalars'],1)
            self.assertEqual(report['emittedProducerOccurrences'],1)
            self.assertFalse(report['externalActivationInterface'])
            self.assertFalse(report['singleCompleteBinaryGenerated'])
            self.assertFalse(report['wholeModelParity'])
            self.assertTrue((root/'complete-model.metal').is_file())


if __name__=='__main__':unittest.main()

"""Whole pipeline phase ordering, using mocks; no model numerical admission."""
import json
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import qwen_complete_colab_run as pipeline


class PipelineOrderTest(unittest.TestCase):
    def test_restart_preserves_exact_evidence_without_trusting_prior_coverage(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'progress.json'
            domain={'first':1,'exclusiveLimit':4,'count':3}
            original=json.dumps({'requestedContextDomain':domain,'completedModelClosures':[1],
                'compiledContexts':[1],'validatedContexts':[],'status':'incomplete'},indent=2).encode()
            path.write_bytes(original)
            record=pipeline.preserve_previous_progress(path,domain)
            self.assertEqual(Path(record['path']).read_bytes(),original)
            self.assertEqual(path.read_bytes(),original)
            self.assertFalse(record['previousCoverageUsedWithoutVerification'])
            self.assertEqual(record,pipeline.preserve_previous_progress(path,domain))
            with self.assertRaisesRegex(ValueError,'incompatible context domain'):
                pipeline.preserve_previous_progress(path,dict(domain,exclusiveLimit=5))
            self.assertEqual(path.read_bytes(),original)

    def validation_fixture(self):
        reports=[]
        for n in range(1,4):
            reports.append({'positions':n,'binarySha256':'same-final-binary','corpusLogitParity':True,
                'cases':[{'jointComparisons':2,'independentComparisons':2,'independentCalls':2,
                    'jointDivergences':0,'independentDivergences':0,'jointSeconds':.01,
                    'independentTotalSeconds':.03,'processMetrics':{'exitCode':0,
                        'wallSeconds':.05,'peakRssBytes':1024*n}}]})
        chat={'binarySha256':'same-final-binary','corpusTextFlowParity':True,
              'cases':[{'equalBytes':True,'processMetrics':{'exitCode':0,'peakRssBytes':4096,'wallSeconds':1.0},
                  'generationMetrics':{'promptTokens':10,'sampledSteps':2,'emittedTokens':1,
                      'encodeSeconds':0.01,'firstForwardSeconds':0.1,'firstTokenSeconds':0.2,
                      'subsequentGenerationSeconds':0.1,'textFlowSeconds':0.4}}]}
        return reports,chat,{'binarySha256':'same-final-binary'}

    def test_complete_corpus_summary_retains_numerical_admission_boundary(self):
        reports,chat,built=self.validation_fixture()
        summary=pipeline.summarize_complete_validation(4,2,reports,chat,built)
        self.assertEqual(summary['validatedContexts'],[1,2,3])
        self.assertEqual(summary['jointComparisons'],6)
        self.assertEqual(summary['independentComparisons'],6)
        self.assertEqual(summary['peakLogitValidationRssBytes'],3072)
        self.assertTrue(summary['wholeExecutableCorpusParity'])
        self.assertFalse(summary['wholeModelParity'])
        self.assertFalse(summary['fullContextDomainAdmitted'])
        self.assertFalse(summary['unseenInputsCertified'])

    def test_incomplete_or_inconsistent_final_validation_is_rejected(self):
        reports,chat,built=self.validation_fixture()
        with self.assertRaisesRegex(ValueError,'Every context'):
            pipeline.summarize_complete_validation(4,2,reports[:-1],chat,built)
        mutations=[('positions',1),('binarySha256','another-binary'),('corpusLogitParity',False)]
        for field,value in mutations:
            damaged=copy.deepcopy(reports);damaged[1][field]=value
            with self.assertRaises(ValueError):pipeline.summarize_complete_validation(4,2,damaged,chat,built)
        for field,value in [('independentCalls',1),('jointDivergences',1),('jointSeconds',float('nan'))]:
            damaged=copy.deepcopy(reports);damaged[0]['cases'][0][field]=value
            with self.assertRaises(ValueError):pipeline.summarize_complete_validation(4,2,damaged,chat,built)
        damaged=copy.deepcopy(reports);damaged[0]['cases'][0]['processMetrics']['peakRssBytes']=None
        with self.assertRaisesRegex(ValueError,'memory measurement'):
            pipeline.summarize_complete_validation(4,2,damaged,chat,built)
        damaged=copy.deepcopy(chat);damaged['binarySha256']='another-binary'
        with self.assertRaisesRegex(ValueError,'Same complete executable'):
            pipeline.summarize_complete_validation(4,2,reports,damaged,built)
        damaged=copy.deepcopy(chat);damaged['cases'][0].pop('generationMetrics')
        with self.assertRaisesRegex(ValueError,'token metrics missing'):
            pipeline.summarize_complete_validation(4,2,reports,damaged,built)
        for field,value in [('sampledSteps',0),('firstTokenSeconds',float('nan')),('textFlowSeconds',None)]:
            damaged=copy.deepcopy(chat);damaged['cases'][0]['generationMetrics'][field]=value
            with self.assertRaises(ValueError):pipeline.summarize_complete_validation(4,2,reports,damaged,built)

    def test_missing_native_tool_does_not_truncate_closure_generation(self):
        events=[]
        class Constants:
            metadata={'sha256':'test-only'}
            def close(self):events.append('closed')
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);checkpoint=root/'checkpoint';checkpoint.mkdir()
            (checkpoint/'config.json').write_text(json.dumps({'text_config':{
                'max_position_embeddings':4,'hidden_size':8,'vocab_size':2}}))
            output=root/'output'
            def generate(checkpoint,directory,n,registry,**kwargs):
                directory.mkdir(parents=True)
                report={'fixedContext':n,'allDecoderLayersResolved':True,'logits':2}
                (directory/'closure-report.json').write_text(json.dumps(report))
                events.append(('closure',n));return directory/'complete-model.json',report
            def emit(descriptor,report,directory,n,**kwargs):
                events.append(('emission',n))
                result={'fixedContext':n,'independentFunctions':2}
                (directory/'metal-emission-report.json').write_text(json.dumps(result))
                return result
            def native(directory,report,emission,compiler):
                events.append(('native',report['fixedContext']))
                self.assertEqual(report['fixedContext'],emission['fixedContext'])
                raise RuntimeError('Native Metal tool unavailable')
            argv=['compiler',str(checkpoint),str(output),'dispatcher','rotary']
            with patch('sys.argv',argv),patch.object(pipeline,'SHARDS',{}),\
                 patch.object(pipeline,'build_frozen_frontend',return_value=('source',{})),\
                 patch.object(pipeline,'RopeConstants',return_value=Constants()),\
                 patch.object(pipeline,'CompleteScheduleRegistry'),\
                 patch.object(pipeline,'generate_context',side_effect=generate),\
                 patch.object(pipeline,'emit_complete_context',side_effect=emit),\
                 patch.object(pipeline,'compile_complete_context',side_effect=native):
                with self.assertRaisesRegex(RuntimeError,'Native Metal tool unavailable'):pipeline.main()
            self.assertEqual(events,[('closure',1),('emission',1),('closure',2),('emission',2),
                ('closure',3),('emission',3),('native',1),'closed'])
            state=json.loads((output/'progress.json').read_text())
            self.assertEqual(state['requestedContextDomain']['exclusiveLimit'],4)
            self.assertEqual(state['completedModelClosures'],[1,2,3])
            self.assertEqual(state['nativeSourceContexts'],[1,2,3])
            self.assertEqual(state['compiledContexts'],[])
            self.assertFalse(state['singleCompleteBinaryGenerated'])
            self.assertFalse(state['wholeModelParity'])
            self.assertEqual(state['status'],'incomplete')


if __name__=='__main__':unittest.main()

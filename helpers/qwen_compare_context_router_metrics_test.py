import hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
from qwen_compare_context_router_metrics import compare


class RouterMetricComparisonTests(unittest.TestCase):
    def fixture(self,p):
        c=p/'compiled';r=p/'native';m=p/'candidate';(c/'n1').mkdir(parents=True);r.mkdir();m.mkdir()
        x=np.zeros((2,5120),dtype=np.float32);words=np.arange(4*248320,dtype=np.uint32).reshape(4,248320);sha=hashlib.sha256(x.view(np.uint32).tobytes()).hexdigest()
        shared={'positions':1,'cases':2,'repeats':2,'decoderLayers':64,'vocabulary':248320,'referenceSha256':'pinned-reference','hostF32OutputReadbackIncluded':True}
        compiled={**shared,'jointDivergences':0,'inputWordsSha256':sha,'forwardSeconds':[100,2,100,4],'run':{}}
        native={**shared,'divergences':0,'gatedDeltaPackedEffective':False,'inputF32WordsSha256':sha,'checkpointConfigSha256':'config','forwardSeconds':[[100,1],[100,2]],'referenceSources':{},'mlxMemory':{}}
        (c/'result.json').write_text(json.dumps({'lengths':{'1':compiled},'binarySha256':'binary'}));(r/'result.json').write_text(json.dumps(native));(r/'process-metrics.json').write_text('{}');(m/'emission.json').write_text(json.dumps({'checkpointConfigSha256':'config','binarySha256':'binary'}));(m/'context').write_bytes(b'code')
        np.savez(c/'n1/joint.npz',inputF32=x,actualF32Words=words,expectedF32Words=words);np.savez(r/'actual.npz',inputF32=x,actualF32Words=words)
        return c,r,m

    def test_matching_host_output_scope_excludes_each_first_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            c,r,m=self.fixture(Path(d));result=compare(c,r,1,m)
            self.assertEqual(result['compiledOverNativeMedianRatio'],2)
            self.assertFalse(result['generationMetricsAvailable'])
            self.assertFalse(result['physicalMemoryAdvantageAdmitted'])

    def test_wrong_input_hash_and_missing_host_readback_rejected(self):
        for mutation in ({'inputF32WordsSha256':'wrong'},{'hostF32OutputReadbackIncluded':False}):
            with tempfile.TemporaryDirectory() as d:
                c,r,m=self.fixture(Path(d));record=json.loads((r/'result.json').read_text());record.update(mutation);(r/'result.json').write_text(json.dumps(record))
                with self.assertRaises(ValueError):compare(c,r,1,m)

if __name__=='__main__':unittest.main()

"""Real producer differential check; not native or whole-model parity."""
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from qwen_compile_store import CompileStore
from qwen_complete_qmm_projection import lower as qmm
from qwen_complete_wide_projection import lower as wide
from qwen_metal_unrolled_qmm import partitions
from qwen_complete_scalar_backend import SelectedProjectionInputs


class HeadPruningTests(unittest.TestCase):
    def test_selected_last_producer_matches_complete_batch(self):
        self.comparisons=[]
        name='language_model.lm_head.weight';prefix=name.removesuffix('.weight')
        data={name:('U32',[1,8],struct.pack('<8I',*([0x76543210]*8))),
              prefix+'.scales':('BF16',[1,1],struct.pack('<H',0x3f81)),
              prefix+'.biases':('BF16',[1,1],struct.pack('<H',0xbc00))}
        reader=SimpleNamespace(tensors={key:(raw,0,{'dtype':dtype,'shape':shape}) for key,(dtype,shape,raw) in data.items()})
        reader.stored=lambda key,row,col:struct.unpack_from('<I' if data[key][0]=='U32' else '<H',data[key][2],col*(4 if data[key][0]=='U32' else 2))[0]
        for n,lower,kind in ((2,wide,'affine-qmv-wide-f32-sub8-kl8'),(13,qmm,'qmm-bf16')):
            inputs=tuple(tuple('X'+str(p*64+i+1) for i in range(64)) for p in range(n))
            plan=SimpleNamespace(vectors=n,width=64,rows=1,kind=kind,reduction_lanes=8,vector_tile=32 if n==13 else 2,partitions=partitions(64,1,n))
            with tempfile.TemporaryDirectory() as directory:
                signatures=[];counts=[]
                for selected,sparse in ((None,False),((n-1,),False),((n-1,),True)):
                    with CompileStore(Path(directory)/(str(selected)+str(sparse)),sum(inputs,()),{'dtype':'BF16'}) as store:
                        actual_inputs=SelectedProjectionInputs(n,{n-1:inputs[-1]}) if sparse else inputs
                        outputs=lower(store,reader,name,actual_inputs,plan,output_positions=selected)
                        producers={ident:json.loads(node) for ident,node in store.db.execute('SELECT id,structured FROM producers')}
                        memo={}
                        def digest_node(node):
                            if isinstance(node,list):return [digest_node(child) for child in node]
                            if not isinstance(node,dict):return node
                            if node.get('kind')=='local':return resolve(node['name'])
                            return {key:digest_node(value) for key,value in node.items()}
                        def resolve(value):
                            if value in store.input_set:return value
                            if value not in memo:
                                node=producers[int(value[1:])-store.offset]
                                memo[value]=hashlib.sha256(json.dumps(digest_node(node),sort_keys=True).encode()).hexdigest()
                            return memo[value]
                        signatures.append(resolve(outputs[-1][0]));counts.append(len(producers))
                        stages=[row[0] for row in store.db.execute('SELECT name FROM stages')]
                        if selected is not None:
                            self.assertEqual(len(outputs),1);self.assertEqual(len(stages),1)
                            self.assertIn(f':N{n}:p{n-1}:',stages[0])
                            self.assertEqual(outputs,lower(store,reader,name,inputs,plan,output_positions=selected))
                        for invalid in ((),(n,),(-1,),(True,),(0,0)):
                            with self.assertRaises(ValueError):lower(store,reader,name,inputs,plan,output_positions=invalid)
                self.comparisons.append({'fixedContext':n,'fullBatchProducers':counts[0],'lastOnlyProducers':counts[1],'lastProducerFingerprintDifferences':int(signatures[0]!=signatures[1]),'signature':signatures[0]})
                self.assertEqual(signatures[0],signatures[1])
                self.assertEqual(signatures[0],signatures[2])
                self.assertEqual(counts[1],counts[2])
                self.assertLess(counts[1],counts[0])


if __name__=='__main__':unittest.main()

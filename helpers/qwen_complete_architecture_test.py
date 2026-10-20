"""Complete architecture wiring regression; this does not test numerical parity."""
import unittest
from types import SimpleNamespace
from qwen_complete_architecture import QwenArchitecture


class CompleteArchitectureTest(unittest.TestCase):
    def setUp(self):
        self.architecture=QwenArchitecture(5120,17408,64,248320,262144,4,
                                         24,4,256,16,48,128,128,4,1e-6)
        self.reader=SimpleNamespace(tensors={
            name:(None,0,{'dtype':dtype,'shape':shape,'data_offsets':[0,1]})
            for name,(dtype,shape) in self.architecture.tensor_contract().items()})

    def test_complete_causal_batch_reaches_last_logits(self):
        architecture=self.architecture
        events=[]
        # Test-only opaque bindings make topology checks small. This backend
        # cannot emit inference code and is never an executable parity source.
        class WiringBackend:
            def require_complete_schedule(self,a,n):events.append(('schedule',n))
            def rms(self,r,name,x,**kw):events.append(('rms',name,len(x)));return x
            def rms_last(self,r,name,x,**kw):
                events.append(("selected-rms",len(x),len(x)-1))
                return self.rms(r,name,x,**kw)
            def terminal_mlp(self,r,p,x,a):
                events.append(('terminal-mlp',p,len(x),len(x)-1))
                norm=self.rms(r,p+'post_attention_layernorm.weight',x,epsilon=a.epsilon)
                gate=self.project(r,p+'mlp.gate_proj.weight',norm)
                up=self.project(r,p+'mlp.up_proj.weight',norm)
                down=self.project(r,p+'mlp.down_proj.weight',self.swiglu_bf16(gate,up))
                return self.add_bf16(x,down)
            def gated_delta(self,r,p,x,a):events.append(('gdn',p));return x
            def full_attention(self,r,p,x,a):events.append(('fa',p));return x
            def add_bf16(self,x,y):return x
            def swiglu_bf16(self,x,y):return x
            def project_last(self,r,name,x):
                events.append(('selected-head',len(x),len(x[0]),len(x)-1))
                return self.project(r,name,x)[-1]
            def project(self,r,name,x):
                events.append(('projection',name,len(x),len(x[0])))
                width=(architecture.vocab if name.endswith('lm_head.weight') else
                       architecture.hidden if name.endswith('down_proj.weight') else
                       architecture.intermediate)
                return tuple(tuple(f'{name}:position:{i}' for _ in range(width))
                             for i in range(len(x)))
        x=(('X1',)*architecture.hidden,('X5121',)*architecture.hidden)
        outputs=architecture.compile(self.reader,WiringBackend(),2,x)
        self.assertEqual(len(outputs),architecture.vocab)
        self.assertTrue(all(value.endswith('position:1') for value in outputs))
        self.assertEqual(sum(e[0]=='gdn' for e in events),48)
        self.assertEqual(sum(e[0]=='fa' for e in events),16)
        self.assertEqual(sum(e[0]=='rms' for e in events),129)
        self.assertIn(('terminal-mlp','language_model.model.layers.63.',2,1),events)
        self.assertIn(('selected-head',2,5120,1),events)
        self.assertIn(('selected-rms',2,1),events)
        self.assertEqual(events[-1],('projection','language_model.lm_head.weight',2,5120))
        self.assertEqual(sum(e[0]=='projection' for e in events),193)

    def test_incompatible_checkpoint_fails_before_backend_or_first_stage(self):
        del self.reader.tensors['language_model.model.layers.63.self_attn.k_proj.biases']
        with self.assertRaisesRegex(ValueError,'Missing architecture tensor'):
            self.architecture.compile(self.reader,object(),1,[('X1',)*5120])
        for n in (0,262144,True):
            with self.assertRaisesRegex(ValueError,'Context must be fixed'):
                self.architecture.compile(self.reader,object(),n,[])


if __name__=='__main__':unittest.main()

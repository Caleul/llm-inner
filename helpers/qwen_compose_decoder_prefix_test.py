"""Provenance and foreign-call gates for original-input decoder composition."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from qwen_compose_decoder_prefix import component

class PrefixCompositionTests(unittest.TestCase):
    def fixture(self,root,index=0,body='input.to_vec()'):
        root.mkdir();raw=('pub fn predict_linear_inputs(input:&[f64])->Vec<f64>{'+body+'}').encode()
        (root/'linear-inputs.rs').write_bytes(raw)
        metadata={'sourceSha256':hashlib.sha256(raw).hexdigest(),'outputCoordinates':5120,'mlp':{},'layerIndex':index,'inputGammaCertificate':{'tensor':f'language_model.model.layers.{index}.input_layernorm.weight'}}
        (root/'emission.json').write_text(json.dumps(metadata));return root

    def test_local_memory_call_and_exact_layer_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=self.fixture(Path(tmp)/'layer',1)
            self.assertIn('input.to_vec()',component(root,1)[1])
            with self.assertRaisesRegex(ValueError,'original layer order'):component(root,0)

    def test_changed_source_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=self.fixture(Path(tmp)/'layer');(root/'linear-inputs.rs').write_text('pub fn different(){}')
            with self.assertRaisesRegex(ValueError,'changed after emission'):component(root,0)

    def test_foreign_calls_rejected_regardless_of_name(self):
        for body in ('hidden_forward(input)','model::forward(input)','input.forward()','vec![hidden_forward(input)]','assert!(hidden_forward(input));input.to_vec()'):
            with self.subTest(body=body),tempfile.TemporaryDirectory() as tmp:
                root=self.fixture(Path(tmp)/'layer',body=body)
                with self.assertRaisesRegex(ValueError,'unverified function call'):component(root,0)

    def test_malformed_source_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=self.fixture(Path(tmp)/'layer',body='let = ;')
            with self.assertRaisesRegex(ValueError,'Malformed'):component(root,0)

if __name__=='__main__':unittest.main()

import unittest
import numpy as np
from qwen_compile_embedding_lookup import fold_row,bf16

class EmbeddingLookupTests(unittest.TestCase):
    def test_native_bf16_product_boundary_is_not_collapsed_into_affine_fma(self):
        # 1.0078125*3 rounds at the product boundary before subtracting3.
        actual=fold_row([0x33333333]*8,[0x3f81],[0xc040],64)
        one_round=bf16(np.array([1.0078125*3-3],dtype=np.float32))[0]
        self.assertTrue(np.all(actual==0x3d00))
        self.assertNotEqual(actual[0],one_round)
    def test_complete_table_resume_and_corruption_gate(self):
        import tempfile,json,struct
        from pathlib import Path
        from qwen_compile_embedding_lookup import build
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);checkpoint=root/'checkpoint';checkpoint.mkdir()
            (checkpoint/'config.json').write_text(json.dumps({'model_type':'qwen3_5','quantization':{'group_size':64,'bits':4,'mode':'affine'},'text_config':{'vocab_size':2,'hidden_size':64}}))
            prefix='language_model.model.embed_tokens'
            arrays=[(prefix+'.weight','U32',[2,8],struct.pack('<16I',*([0x76543210]*16))),
                    (prefix+'.scales','BF16',[2,1],struct.pack('<2H',0x3f80,0x4000)),
                    (prefix+'.biases','BF16',[2,1],struct.pack('<2H',0,0x3f80))]
            header={};raw=b''
            for name,dtype,shape,data in arrays:
                header[name]={'dtype':dtype,'shape':shape,'data_offsets':[len(raw),len(raw)+len(data)]};raw+=data
            encoded=json.dumps(header).encode()
            (checkpoint/'model.safetensors').write_bytes(struct.pack('<Q',len(encoded))+encoded+raw)
            source,report=build(checkpoint,root/'out')
            self.assertEqual(report['rows'],2);self.assertEqual(report['bytes'],256)
            self.assertIn('include_bytes!',source)
            _,resumed=build(checkpoint,root/'out');self.assertEqual(report['sha256'],resumed['sha256'])
            path=root/'out/compiled-embeddings.bf16';bad=bytearray(path.read_bytes());bad[0]^=1;path.write_bytes(bad)
            with self.assertRaisesRegex(ValueError,'bytes changed'):build(checkpoint,root/'out')
            self.assertEqual(path.read_bytes(),bad)

    def test_every_packed_nibble_reaches_corresponding_coordinate(self):
        actual=fold_row([0x76543210,0xfedcba98]*4,[0x3f80],[0],64)
        expected=bf16(np.tile(np.arange(16,dtype=np.float32),4))
        np.testing.assert_array_equal(actual,expected)
        with self.assertRaises(ValueError):fold_row([0],[0],[0],64)

if __name__=='__main__':unittest.main()

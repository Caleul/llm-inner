import json
import tempfile
import unittest
from pathlib import Path
from qwen_compile_tokenizer_frontend import build

class TokenizerFrontendTests(unittest.TestCase):
    def test_fixed_source_embeds_bytes_and_preserves_existing_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);checkpoint=root/'checkpoint';checkpoint.mkdir()
            path=checkpoint/'tokenizer.json';path.write_text(json.dumps({'padding':None,'truncation':None}))
            source,report=build(checkpoint,root/'out')
            self.assertIn('include_bytes!',source)
            self.assertIn('.encode(prompt,false)',source)
            self.assertIn('.decode(ids,false)',source)
            self.assertNotIn('from_file',source)
            self.assertFalse(report['tokenizerCompiled'])
            before=(root/'out/frozen-tokenizer.json').read_bytes()
            path.write_text(json.dumps({'padding':None,'truncation':None,'changed':True}))
            with self.assertRaisesRegex(ValueError,'identity changed'):build(checkpoint,root/'out')
            self.assertEqual((root/'out/frozen-tokenizer.json').read_bytes(),before)
    def test_padding_and_truncation_are_never_used_to_reduce_domain(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for key in ('padding','truncation'):
                (root/'tokenizer.json').write_text(json.dumps({key:{'strategy':'fixed'}}))
                with self.assertRaisesRegex(ValueError,'silently pad or truncate'):build(root,root/'out')
            self.assertFalse((root/'out').exists())

if __name__=='__main__':unittest.main()

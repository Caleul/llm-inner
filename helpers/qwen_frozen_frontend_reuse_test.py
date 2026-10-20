"""Integrated frontend reuses only provenance-verified compile-time data."""
import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch
import qwen_build_frozen_chat_frontend as frontend


class FrontendReuseTests(unittest.TestCase):
    def test_verified_embedding_builder_is_used_before_source_integration(self):
        with tempfile.TemporaryDirectory() as root:
            destination=Path(root)/'chat'; prior=Path(root)/'prior'
            checkpoint=Path(root)/'checkpoint';checkpoint.mkdir()
            (checkpoint/'config.json').write_text(json.dumps({'text_config':{'vocab_size':248320}}))
            with patch.object(frontend,'freeze',return_value={'chatTemplate':'template','options':{'enable_thinking':True,'top_k':20,'top_p':.95},'sourceHashes':{},'provenance':{}}), patch.object(frontend,'generation_constants',return_value='constants\n'), patch.object(frontend,'compile_rust',return_value=('template\n',{})), patch.object(frontend,'build_tokenizer',return_value=('tokenizer\n',{})), patch.object(frontend,'build_embeddings',return_value=('verified_embeddings\n',{'completeEmbeddingTableGenerated':True})) as verify:
                source,report=frontend.build(checkpoint,destination,include_embeddings=True,embedding_directory=prior)
                verify.assert_called_once_with(checkpoint,prior,progress=None)
                self.assertTrue(report['fixedTopKSourceEmitted'])
                self.assertIn('fn frozen_top_k',source)
                self.assertIn('verified_embeddings',source)
                self.assertFalse(report['wholeModelParity'])
                self.assertFalse(report['singleCompleteBinaryGenerated'])
                verify.side_effect=ValueError('Existing compiled embedding bytes changed')
                before=(destination/'frozen-chat.rs').read_bytes()
                with self.assertRaisesRegex(ValueError,'bytes changed'):
                    frontend.build(checkpoint,destination,include_embeddings=True,embedding_directory=prior)
                self.assertEqual(before,(destination/'frozen-chat.rs').read_bytes())


if __name__=='__main__':unittest.main()

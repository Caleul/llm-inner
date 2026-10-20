"""Refuse stale source, changed incorporated leaves and out-of-order layers."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from qwen_compose_context_prefix import component


class PrefixProvenanceTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.leaf=self.root/'weights.bin';self.leaf.write_bytes(b'fixed coefficient words')
        self.source='pub fn predict_vectors(input:&[f32])->Vec<f32>{let weights=include_bytes!('+json.dumps(str(self.leaf))+');input.to_vec()}\nuse std::io::{Read,Write};fn main(){}'
        (self.root/'context.rs').write_text(self.source)
        self.meta={'completeLayer':True,'divergences':0,'layerIndex':0,'sourceSha256':hashlib.sha256(self.source.encode()).hexdigest(),'coefficients':{'sha256':hashlib.sha256(self.leaf.read_bytes()).hexdigest()}}
        self.save()
    def save(self):(self.root/'result.json').write_text(json.dumps(self.meta))
    def test_known_source_and_leaves_are_preserved(self):
        _,body,_=component(self.root,0)
        self.assertIn('include_bytes!',body)
    def test_changed_leaf_with_unchanged_source_is_rejected(self):
        self.leaf.write_bytes(b'changed coefficient words')
        with self.assertRaisesRegex(ValueError,'incorporated leaf'):component(self.root,0)
    def test_changed_source_is_rejected(self):
        (self.root/'context.rs').write_text(self.source+' ')
        with self.assertRaisesRegex(ValueError,'source changed'):component(self.root,0)
    def test_layer_order_cannot_be_skipped(self):
        with self.assertRaisesRegex(ValueError,'ordered decoder'):component(self.root,1)


if __name__=='__main__':unittest.main()

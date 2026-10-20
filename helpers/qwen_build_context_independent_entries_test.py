import unittest
from qwen_build_context_independent_entries import bind_source
from tree_sitter import Language,Parser
import tree_sitter_rust


class FixedContextOwnerTests(unittest.TestCase):
    def test_trace_removed_without_changing_fixed_producers(self):
        source='''pub fn predict_vectors(input:&[f32])->Vec<f32>{assert_eq!(input.len(),15360);let own_payload=17usize;let mut trace=Vec::with_capacity(1231360);let stage_output=__qwen_compile_stage_0(input,own_payload);trace.extend_from_slice(&stage_output);let logits=__qwen_compile_stage_64(&stage_output,own_payload);trace.extend_from_slice(&logits);trace}use std::io::{Read,Write};fn main(){}#[inline(always)]fn __qwen_compile_stage_0(input:&[f32],own_payload:usize)->Vec<f32>{input.to_vec()}#[inline(always)]fn __qwen_compile_stage_64(input:&[f32],own_payload:usize)->Vec<f32>{vec![input[0];248320]}'''
        result=bind_source(source,3)
        self.assertFalse(Parser(Language(tree_sitter_rust.language())).parse(result.encode()).root_node.has_error)
        self.assertNotIn('trace.',result)
        self.assertIn('assert_eq!(input_len,15360)',result)
        self.assertIn('let stage_output=__qwen_compile_stage_0(input,own_payload)',result)
        self.assertIn('logits[bound_row]',result)
        self.assertIn('let own_payload=17usize',result)
        self.assertIn('fn(*const f32,usize)->f32;248320',result)

    def test_incomplete_owner_rejected(self):
        with self.assertRaises(ValueError):bind_source('pub fn predict_vectors(input:&[f32])->Vec<f32>{vec![]}fn main(){}',3)

    def test_complete_local_gpu_call_precedes_independent_selection(self):
        source='pub fn predict_vectors(input:&[f32])->Vec<f32>{assert_eq!(input.len(),15360);unsafe{let stage_output=__qwen_compile_stage_64(&stage_output,own_payload,&batch);batch.read(&stage_output)}}fn main(){}'
        result=bind_source(source,3)
        self.assertFalse(Parser(Language(tree_sitter_rust.language())).parse(result.encode()).root_node.has_error)
        self.assertIn('batch.read(&stage_output)}};assert_eq!(logits.len()',result)
        self.assertIn('logits[bound_row]',result)

if __name__=='__main__':unittest.main()

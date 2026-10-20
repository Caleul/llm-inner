import unittest
from qwen_independent_selection_certificate import certify,TAIL


class IndependentSelectionTests(unittest.TestCase):
    def source(self):
        calls='let stage_output=__qwen_compile_stage_0(input,own_payload);'+''.join(f'let next_output=__qwen_compile_stage_{i}(&stage_output[..],own_payload);let stage_output=next_output;' for i in range(1,64))+'let logits=__qwen_compile_stage_64(&stage_output[..],own_payload);'
        return 'unsafe extern "C" fn qwen_n3_math_owner(input:*const f32,len:usize,bound_row:usize,joint_output:*mut f32)->f32{'+calls+TAIL+'}'+''.join(f'fn __qwen_compile_stage_{i}(input:&[f32],rom:usize)->Vec<f32>{{input.to_vec()}}' for i in range(65))

    def test_all_rows_follow_identical_math_before_selection(self):
        self.assertEqual(certify(self.source(),'qwen_n3_math_owner')['entries'],248320)

    def test_selection_leaking_into_math_or_changed_tail_rejected(self):
        for text in (self.source().replace('input,own_payload','input,bound_row',1),self.source().replace('logits[bound_row]','logits[0]'),self.source().replace('input.to_vec()','vec![bound_row as f32]',1),self.source().replace('__qwen_compile_stage_4(','__qwen_compile_stage_3(',1)):
            with self.assertRaises(ValueError):certify(text,'qwen_n3_math_owner')

    def gpu_source(self):
        calls='let stage_output=__qwen_compile_stage_0(&uploaded,own_payload,&batch);'+''.join(f'let stage_output=__qwen_compile_stage_{i}(&stage_output,own_payload,&batch);' for i in range(1,65))
        prefix='assert_eq!(len,15360);let logits={unsafe{'+calls+'batch.read(&stage_output)}};'
        stages=''.join(f'fn __qwen_compile_stage_{i}(input:&View,rom:usize,batch:&Batch)->View{{input.clone()}}' for i in range(65))
        return 'unsafe extern "C" fn qwen_n3_math_owner(input:*const f32,len:usize,bound_row:usize,joint_output:*mut f32)->f32{'+prefix+TAIL+'}'+stages

    def test_local_gpu_readback_dominates_copy_or_coordinate_selection(self):
        self.assertEqual(certify(self.gpu_source(),'qwen_n3_math_owner')['entries'],248320)

    def test_gpu_output_selection_cannot_enter_readback(self):
        with self.assertRaises(ValueError):certify(self.gpu_source().replace('batch.read(&stage_output)','batch.read(&stage_output,bound_row)'),'qwen_n3_math_owner')

if __name__=='__main__':unittest.main()

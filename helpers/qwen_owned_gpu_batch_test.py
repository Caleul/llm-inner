import unittest
from qwen_owned_gpu_batch import lower


FIXED='''let output=unsafe{let input=&converted[..];
    let pool=send0(class("NSAutoreleasePool"),sel("new"));
    static COMMAND_QUEUE:std::sync::OnceLock<usize>=std::sync::OnceLock::new();
    let library_bytes=include_bytes!("pinned.archive");
    let incoming=send_bytes(device,sel("newBufferWithBytes:length:options:"),input.as_ptr() as *const c_void,bytes,0);
    let command=send0(queue,sel("commandBuffer"));
    send_buffer(encoder,sel("setBuffer:offset:atIndex:"),incoming,0,0);
    send_dispatch(encoder,sel("dispatchThreads:threadsPerThreadgroup:"),Size{width:96,height:1,depth:1},Size{width:32,height:1,depth:1});
    send0(encoder,sel("endEncoding"));send0(command,sel("commit"));send0(command,sel("waitUntilCompleted"));
    assert_eq!(send_status(command,sel("status")),4,"Metal command failed");
    let output=std::slice::from_raw_parts(send0(outgoing,sel("contents")) as *const f32,12).to_vec();
    for value in [incoming,outgoing] {send0(value,sel("release"));}
    send0(pool,sel("drain"));output
};output'''


class OwnedGpuBatchTests(unittest.TestCase):
    def test_fixed_kernel_and_dispatch_preserved_with_gpu_offset(self):
        result,meta=lower(FIXED)
        self.assertIn('include_bytes!("pinned.archive")',result)
        self.assertIn('Size{width:96,height:1,depth:1},Size{width:32,height:1,depth:1}',result)
        self.assertIn('incoming,input.offset,0',result)
        self.assertNotIn('waitUntilCompleted',result)
        self.assertFalse(meta['kernelArithmeticChanged'])

    def test_scalar_cpu_activation_cannot_enter_candidate(self):
        with self.assertRaisesRegex(ValueError,'Scalar index'):
            lower(FIXED+';let corrupt=output[0]+1.0;')

    def test_unrecognized_host_copy_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'readback'):
            lower(FIXED+';let corrupt=output.to_vec();')

    def test_missing_producer_readback_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'readback'):
            lower(FIXED.replace('as *const f32,12','as *const f32,changed_length'))

    def test_only_fixed_terminal_output_slice_can_be_an_alias(self):
        source=FIXED.rsplit(';output',1)[0]+';all_logits[496640..744960].to_vec()'
        result,_=lower(source)
        self.assertTrue(result.endswith(';all_logits.slice(496640,744960).view()'))
        with self.assertRaisesRegex(ValueError,'readback'):
            lower(source.replace('496640..744960','variable..744960'))


if __name__=='__main__':unittest.main()

import subprocess,sys,tempfile,unittest
from pathlib import Path
from qwen_share_context_weights import share,declaration
from qwen_inline_stage_compilation import initializer_certificate


class ImmutableWeightSharingTests(unittest.TestCase):
    def test_changed_rom_range_rejected(self):
        source='let coeff1_bytes=(own_payload+17) as *const u8;let coeff1=send_bytes(device,sel("newBufferWithBytes:length:options:"),coeff1_bytes as *const c_void,8,0);'
        for records in ([{'payloadOffset':18,'bytes':8}],[{'payloadOffset':17,'bytes':7}]):
            with self.assertRaises(ValueError):share(source,records)

    @unittest.skipUnless(sys.platform=='darwin','Native Rust fixture')
    def test_different_calls_share_weights_but_recompute_input_results(self):
        stage='''#[inline(always)]fn __qwen_compile_stage_INDEX(input:&[f32],own_payload:usize)->Vec<f32>{static CONSTANTS:std::sync::OnceLock<(usize,usize)>=std::sync::OnceLock::new();let handles=CONSTANTS.get_or_init(||unsafe{let device=MTLCreateSystemDefaultDevice();let coeff1_bytes=(own_payload+0) as *const u8;let coeff1=send_bytes(device,sel("newBufferWithBytes:length:options:"),coeff1_bytes as *const c_void,4,0);let coeff2_bytes=(own_payload+4) as *const u8;let coeff2=send_bytes(device,sel("newBufferWithBytes:length:options:"),coeff2_bytes as *const c_void,4,0);(coeff1 as usize,coeff2 as usize)});vec![input[0]+handles.0 as f32+handles.1 as f32]}'''
        stages=stage.replace('INDEX','0')+stage.replace('INDEX','1')
        closed,certificate=share(stages,[{'payloadOffset':0,'bytes':4},{'payloadOffset':4,'bytes':4}])
        self.assertEqual(certificate['uniqueImmutableLeaves'],2)
        self.assertEqual(initializer_certificate(closed,2)['approvedImmutableInitializerClosures'],6)
        stubs='''use std::ffi::c_void;type Id=*mut c_void;static COPIES:std::sync::atomic::AtomicUsize=std::sync::atomic::AtomicUsize::new(0);fn MTLCreateSystemDefaultDevice()->Id{1usize as Id}fn sel(_: &str)->Id{1usize as Id}unsafe fn send_bytes(_:Id,_:Id,p:*const c_void,n:usize,_:usize)->Id{assert_eq!(n,4);COPIES.fetch_add(1,std::sync::atomic::Ordering::SeqCst);*(p as *const u32) as usize as Id}'''
        harness='''fn main(){let weights=[17u32,42];let rom=weights.as_ptr() as usize;assert_eq!(__qwen_compile_stage_0(&[1.0],rom),[60.0]);assert_eq!(__qwen_compile_stage_1(&[2.0],rom),[61.0]);assert_eq!(__qwen_compile_stage_0(&[3.0],rom),[62.0]);assert_eq!(COPIES.load(std::sync::atomic::Ordering::SeqCst),2);}'''
        with tempfile.TemporaryDirectory() as scratch:
            p=Path(scratch);(p/'fixture.rs').write_text(stubs+declaration(2)+closed+harness)
            subprocess.run(['rustc','--edition=2021','--cap-lints','allow',str(p/'fixture.rs'),'-o',str(p/'fixture')],check=True,capture_output=True)
            subprocess.run([str(p/'fixture')],check=True,capture_output=True)

if __name__=='__main__':unittest.main()

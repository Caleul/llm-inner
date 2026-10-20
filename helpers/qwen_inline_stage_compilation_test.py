"""Check compiler-only splitting preserves values and leaves no stage calls."""
import struct,subprocess,tempfile,unittest
from pathlib import Path
from qwen_inline_stage_compilation import definition,audit


class InlineStageCompilationTest(unittest.TestCase):
    def test_independent_compiler_checks_inline_to_one_math_owner(self):
        text=definition(0,'assert_eq!(input.len(),2);vec![input[0],input[1]]')+definition(1,'assert_eq!(input.len(),2);vec![input[1],input[0]]')
        text+='#[inline(never)]fn owner(input:&[f32])->Vec<f32>{let first=__qwen_compile_stage_0(input,0);__qwen_compile_stage_1(&first,0)}'
        text+='use std::io::Write;fn main(){let input=std::hint::black_box([-0.0f32,f32::from_bits(0x7fc01234)]);for v in owner(&input){std::io::stdout().write_all(&v.to_le_bytes()).unwrap();}}'
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);source=root/'probe.rs';source.write_text(text);binary=root/'probe'
            for level in ('0','1'):
                subprocess.run(['rustc','--edition=2021','--cap-lints','allow','-Copt-level='+level,'-Ccodegen-units=1','-Cpanic=abort','--emit=asm,link',str(source),'-o',str(binary)],check=True,capture_output=True)
                self.assertEqual(subprocess.check_output([str(binary)]),struct.pack('<2I',0x7fc01234,0x80000000))
                self.assertEqual(audit(source.with_suffix('.s').read_text(),2)['intermediateStageTransfersInFinalAssembly'],0)

    def test_surviving_stage_definition_or_transfer_is_rejected(self):
        for assembly in ('__qwen_compile_stage_0:\nret\n','bl __qwen_compile_stage_0\n','bl __ZN7context22__qwen_compile_stage_017h0123456789abcdefE\n'):
            with self.assertRaisesRegex(ValueError,'survived'):audit(assembly,1)

    def test_initializer_cannot_capture_activations_or_run_inference(self):
        closure='bl __ZN7context22__qwen_compile_stage_028_$u7b$$u7b$closure$u7d$$u7d$17h0123456789abcdefE\n'
        with self.assertRaisesRegex(ValueError,'Source certificate'):audit(closure,1)
        source=definition(0,'static COMMAND_QUEUE:std::sync::OnceLock<usize>=std::sync::OnceLock::new();let queue=COMMAND_QUEUE.get_or_init(||send0(device,sel("newCommandQueue")) as usize);vec![input[0]]')
        self.assertEqual(audit(closure,1,source=source)['immutableSystemInitialization']['approvedImmutableInitializerClosures'],1)
        with self.assertRaisesRegex(ValueError,'Activation'):audit(closure,1,source=source.replace('send0(device,sel("newCommandQueue")) as usize','input[0] as usize'))
        with self.assertRaisesRegex(ValueError,'capture'):audit(closure,1,source=source.replace('send0(device,sel("newCommandQueue")) as usize','send0(alias,sel("newCommandQueue")) as usize'))


if __name__=='__main__':unittest.main()

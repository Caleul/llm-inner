"""Executable BF16 entry conversion edge cases and FPCR ownership."""
import platform,subprocess,tempfile,unittest
from pathlib import Path
from qwen_arm_embedding_input import emit

@unittest.skipUnless(platform.system()=='Darwin' and platform.machine()=='arm64','Apple ARM64 backend')
class EmbeddingEntryTests(unittest.TestCase):
    def test_ties_subnormal_zero_nonfinite_and_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);body,r=emit(p,8);self.assertEqual(r['unresolvedRelocations'],0)
            source='fn entry(input:&[f64])->[f64;8]{'+body+'converted}\n'
            source+='fn main(){let words=[0x3f808000u32,0x3f818000,0x00010000,0x80000000,0x7f800000,0xffa10000,0x7f7f8000,0x00008000];let input=words.map(|v|f32::from_bits(v) as f64);let expected=[0x3f800000,0x3f820000,0x00010000,0x80000000,0x7f800000,0xffe10000,0x7f800000,0];let before:u64;unsafe{std::arch::asm!("mrs {v},fpcr",v=out(reg) before);}let actual=entry(&input);let after:u64;unsafe{std::arch::asm!("mrs {v},fpcr",v=out(reg) after);}assert_eq!(before,after);assert_eq!(actual.map(|v|(v as f32).to_bits()),expected);}'
            rust=p/'entry.rs';rust.write_text(source);subprocess.run(['rustc','--edition=2021',str(rust),'-o',str(p/'entry')],check=True,capture_output=True);subprocess.run([str(p/'entry')],check=True,capture_output=True)

    def test_invalid_geometry_rejected(self):
        with self.assertRaises(ValueError):emit('.',0)

if __name__=='__main__':unittest.main()

"""Executable smoke for incorporated residual math and FPCR restoration."""
import platform,subprocess,tempfile,unittest
from pathlib import Path
from qwen_arm_residual import emit

@unittest.skipUnless(platform.system()=='Darwin' and platform.machine()=='arm64','Apple ARM64 backend')
class ResidualTests(unittest.TestCase):
    def test_executable_both_input_layouts_and_rounding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a,ar=emit(root/'a',4,'left','right','result',left_f64=True);b,br=emit(root/'b',4,'left','right','result')
            self.assertEqual(ar['unresolvedRelocations'],0);self.assertEqual(br['unresolvedRelocations'],0)
            source='fn a(left:&[f64],right:&[f32])->[f32;4]{'+a+'result}\nfn b(left:&[f32],right:&[f32])->[f32;4]{'+b+'result}\n'
            source+='fn main(){let left=[1.0f32,-0.0,f32::INFINITY,f32::from_bits(0x3f800000)];let right=[0.00390625f32,-0.0,f32::NEG_INFINITY,0.01171875];let expected=[0x3f800000,0x80000000,0x7fc00000,0x3f820000];let v=a(&left.map(|x|x as f64),&right);let w=b(&left,&right);assert_eq!(v.map(|x|x.to_bits()),expected);assert_eq!(w.map(|x|x.to_bits()),expected);}'
            rust=root/'test.rs';rust.write_text(source);binary=root/'test'
            subprocess.run(['rustc','--edition=2021',str(rust),'-o',str(binary)],check=True,capture_output=True)
            subprocess.run([str(binary)],check=True,capture_output=True)

    def test_invalid_geometry_rejected(self):
        with self.assertRaises(ValueError):emit('.',0,'a','b','r')

if __name__=='__main__':unittest.main()

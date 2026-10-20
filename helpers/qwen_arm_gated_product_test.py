"""Executable smoke for F32 gate precision, BF16 rounding and IEEE edges."""
import platform,subprocess,tempfile,unittest
from pathlib import Path
from qwen_arm_gated_product import emit

@unittest.skipUnless(platform.system()=='Darwin' and platform.machine()=='arm64','Apple ARM64 backend')
class GatedProductTests(unittest.TestCase):
    def test_gate_nonfinite_zero_and_rounding(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);body,r=emit(p,4);self.assertEqual(r['unresolvedRelocations'],0)
            source='fn gate(projected_z:&[f32],sigmoid:&[f32],head_norm:&[f64])->Vec<f32>{'+body+'gated_values}\nfn main(){let got=gate(&[1.0,-0.0,f32::INFINITY,1.0],&[0.5,0.5,0.0,1.00390625],&[2.0,2.0,1.0,1.0]);let expected=[0x3f800000,0x80000000,0x7fc00000,0x3f800000];assert_eq!(got.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),expected);}'
            rust=p/'gate.rs';rust.write_text(source);subprocess.run(['rustc','--edition=2021',str(rust),'-o',str(p/'gate')],check=True,capture_output=True);subprocess.run([str(p/'gate')],check=True,capture_output=True)

    def test_invalid_geometry_rejected(self):
        with self.assertRaises(ValueError):emit('.',0)

if __name__=='__main__':unittest.main()

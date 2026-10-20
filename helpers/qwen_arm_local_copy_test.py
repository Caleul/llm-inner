"""Executable regression for complete typed local producer copies."""
import platform,subprocess,tempfile,unittest
from pathlib import Path
from qwen_arm_local_copy import emit

@unittest.skipUnless(platform.system()=='Darwin' and platform.machine()=='arm64','Apple ARM64 backend')
class LocalCopyTests(unittest.TestCase):
    def test_three_segments_offsets_and_both_dtypes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);body,r=emit(p/'f32',[('a','F64',1,2),('b','F32',0,2),('c','F64',0,1)],'values');other,report=emit(p/'f64',[('b','F32',0,2)],'values',dtype='F64')
            self.assertEqual(r['unresolvedRelocations'],0);self.assertEqual(report['unresolvedRelocations'],0)
            source='fn copy(a:&[f64],b:&[f32],c:&[f64])->Vec<f32>{'+body+'values}\nfn widen(b:&[f32])->Vec<f64>{'+other+'values}\n'
            source+='fn main(){let a=[9.0,1.25,-0.0];let b=[f32::from_bits(0x00010000),f32::INFINITY];let c=[3.75];let got=copy(&a,&b,&c);let expected=[1.25,-0.0,b[0],b[1],3.75];assert_eq!(got.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),expected.map(|v|v.to_bits()));assert_eq!(widen(&b).iter().map(|v|v.to_bits()).collect::<Vec<_>>(),b.map(|v|(v as f64).to_bits()));}'
            rust=p/'copy.rs';rust.write_text(source);subprocess.run(['rustc','--edition=2021',str(rust),'-o',str(p/'copy')],check=True,capture_output=True);subprocess.run([str(p/'copy')],check=True,capture_output=True)

    def test_invalid_geometry_rejected(self):
        with self.assertRaises(ValueError):emit('.',[], 'values')
        with self.assertRaises(ValueError):emit('.',[('a','F32',0,0)],'values')

if __name__=='__main__':unittest.main()

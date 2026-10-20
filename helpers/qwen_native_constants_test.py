"""Native constant leaf addresses, lexical sizes and file-free execution."""
import json,platform,subprocess,tempfile,unittest
from pathlib import Path
from qwen_native_constants import NativeConstants

@unittest.skipUnless(platform.system()=='Darwin' and platform.machine()=='arm64','Apple ARM64 backend')
class NativeConstantTests(unittest.TestCase):
    def test_distinct_lengths_in_repeated_lexical_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=root/'a.bin';b=root/'b.bin';a.write_bytes(bytes(range(17)));b.write_bytes(bytes(range(31)))
            parts=[]
            for name,path in (('a',a),('b',b)):
                text='let coeff1_bytes=include_bytes!('+json.dumps(str(path))+');let coeff1=send_bytes(device,sel("newBufferWithBytes:length:options:"),coeff1_bytes.as_ptr() as *const c_void,coeff1_bytes.len(),0);'
                parts.append(f'let {name}={{'+text+'coeff1};')
            constants=NativeConstants(root/'native');body=constants.incorporate(''.join(parts));objects,report=constants.finish();self.assertEqual(sorted(r['bytes'] for r in report['leaves']),[17,31])
            source='use std::ffi::c_void;unsafe fn sel(_: &str)->usize{0}unsafe fn send_bytes(_:usize,_:usize,p:*const c_void,n:usize,_:usize)->Vec<u8>{std::slice::from_raw_parts(p as *const u8,n).to_vec()}fn main(){let device=0usize;unsafe{'+body+'assert_eq!(a,(0..17).collect::<Vec<u8>>());assert_eq!(b,(0..31).collect::<Vec<u8>>());}}'
            rust=root/'constant.rs';rust.write_text(source);binary=root/'constant';subprocess.run(['rustc','--edition=2021',str(rust),'-o',str(binary)]+[f for obj in objects for f in ('-C','link-arg='+obj)],check=True,capture_output=True)
            a.unlink();b.unlink()
            for path in (root/'native').glob('*.o'):path.unlink()
            for path in (root/'native').glob('*.s'):path.unlink()
            subprocess.run([str(binary)],check=True,capture_output=True)

if __name__=='__main__':unittest.main()

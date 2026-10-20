import os,re,struct,subprocess,sys,tempfile,unittest
from pathlib import Path
from qwen_context_mixed_c_bridge import source


class NativeBridgeTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform=='darwin','Actual native C ABI and Mach-O bridge')
    def test_normal_runtime_dispatches_actual_entry_table(self):
        with tempfile.TemporaryDirectory() as scratch:
            p=Path(scratch);src=p/'context.rs';exe=p/'context'
            src.write_text('''use std::io::Read;#[no_mangle]pub unsafe extern "C" fn qwen_n1_joint_region(input:*const f32,len:usize,row:usize,out:*mut f32)->f32{assert_eq!(len,5120);assert_eq!(row,248320);for i in 0..248320{*out.add(i)=*input+i as f32;}*input}unsafe extern "C" fn entry(input:*const f32,len:usize)->f32{assert_eq!(len,5120);*input+7.0}#[no_mangle]pub static qwen_n1_logit_entries:[unsafe extern "C" fn(*const f32,usize)->f32;248320]=[entry;248320];fn main(){let mut bytes=Vec::new();std::io::stdin().read_to_end(&mut bytes).unwrap();std::hint::black_box(qwen_n1_joint_region as usize);std::hint::black_box(&qwen_n1_logit_entries);}''')
            subprocess.run(['rustc','--edition=2021',str(src),'-o',str(exe)],check=True,capture_output=True)
            syms=subprocess.check_output(['nm',str(exe)],text=True);bindings={1:{}}
            for label,part in [('qwen_n1_joint_region','joint'),('qwen_n1_logit_entries','entries')]:bindings[1][part]=int(re.findall(r'^([0-9a-f]+) [A-Za-z] _'+label+r'$',syms,re.M)[0],16)
            (p/'bridge.c').write_text(source(bindings));subprocess.run(['clang','-dynamiclib','-O2',str(p/'bridge.c'),'-o',str(p/'bridge.dylib')],check=True,capture_output=True)
            packet=struct.pack('<III',1,5120,65536)+struct.pack('<f',1.25)*5120
            result=subprocess.run([str(exe),'1'],input=packet,env=dict(os.environ,DYLD_INSERT_LIBRARIES=str(p/'bridge.dylib')),capture_output=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stderr.decode())
            self.assertEqual(result.stdout,struct.pack('<IIf',0,1,8.25))

if __name__=='__main__':unittest.main()

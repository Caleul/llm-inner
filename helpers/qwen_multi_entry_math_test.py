import unittest
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from qwen_multi_entry_math import incorporate,audit_entries,lower_external_transfers,incorporate_contexts_stream


class MultiEntryTests(unittest.TestCase):
    def test_high_row_bits_and_local_body(self):
        asm='.globl _qwen_math_owner\n_qwen_math_owner:\nret\n.quad _qwen_math_owner\n'
        result=incorporate(asm,248320)
        self.assertEqual(audit_entries(result,248320)['entries'],248320)
        self.assertNotIn('_qwen_math_owner',result)
        self.assertIn('_qwen_logit_65536:\nmovz x2, #0\nmovk x2, #1',result)
        self.assertIn('_qwen_logit_248319:\nmovz x2, #51711\nmovk x2, #3',result)

    def test_context_namespaces_retain_distinct_regions(self):
        text='_qwen_n3_math_owner:\nret\n_qwen_n6_math_owner:\nret\n'
        for n in (3,6):text=incorporate(text,2,owner=f'qwen_n{n}_math_owner',namespace=f'qwen_n{n}')
        for n in (3,6):
            plain=text.replace(f'_qwen_n{n}_logit_','_qwen_logit_').replace(f'Lqwen_n{n}_complete_math','Lqwen_complete_math')
            self.assertEqual(audit_entries(plain,2)['entries'],2)
            self.assertIn(f'_qwen_n{n}_joint_region:',text)
        with self.assertRaises(ValueError):incorporate('_qwen_math_owner:\nret\n',2,namespace='qwen_n0')

    def test_streamed_context_lowering_preserves_distinct_math_and_abi(self):
        text='.globl _qwen_n3_math_owner\n_qwen_n3_math_owner:\nbl _system_call\nret\n.globl _qwen_n6_math_owner\n_qwen_n6_math_owner:\nb _system_tail\nret\n.quad _qwen_n3_math_owner\n'
        with tempfile.TemporaryDirectory() as scratch:
            folder=Path(scratch);source=folder/'source.s';output=folder/'output.s';source.write_text(text)
            certificate=incorporate_contexts_stream(source,output,[3,6],2)
            self.assertEqual(certificate['externalTransfersLowered'],2)
            self.assertEqual(source.read_text(),text)
            for n in (3,6):text=incorporate(text,2,owner=f'qwen_n{n}_math_owner',namespace=f'qwen_n{n}')
            expected,_=lower_external_transfers(text)
            normalized=lambda text:[line for line in text.splitlines() if line.strip()]
            self.assertEqual(normalized(output.read_text()),normalized(expected))
            source.write_text('_qwen_n3_math_owner:\nret\n')
            with self.assertRaises(ValueError):incorporate_contexts_stream(source,output,[3,6],2)

    def test_corrupted_row_binding_rejected(self):
        result=incorporate('_qwen_math_owner:\nret\n',2)
        with self.assertRaises(ValueError):audit_entries(result.replace('movz x2, #1','movz x2, #0'),2)
        with self.assertRaises(ValueError):audit_entries(result.replace('mov x3, xzr','mov x3, x0',1),2)

    def test_ambiguous_or_missing_region_rejected(self):
        for text in ('ret\n','_qwen_math_owner:\nret\n_qwen_math_owner:\nret\n'):
            with self.assertRaises(ValueError):incorporate(text,2)

    def test_far_call_lowering_preserves_local_entry_branch(self):
        text=incorporate('_qwen_math_owner:\nbl _ordinary_abi_call\nb _ordinary_tail_call\nret\n',2)
        result,count=lower_external_transfers(text)
        self.assertEqual(count,2)
        self.assertEqual(audit_entries(result,2)['entries'],2)
        self.assertIn('blr x16',result)
        self.assertIn('br x16',result)
        self.assertIn('.quad _ordinary_abi_call',result)

    @unittest.skipUnless(sys.platform=='darwin','Native ARM64 Darwin adapter')
    def test_native_entry_retains_math_without_joint_caller(self):
        with tempfile.TemporaryDirectory() as scratch:
            folder=Path(scratch);source=folder/'probe.rs';binary=folder/'probe'
            source.write_text('''#[no_mangle]pub unsafe extern "C" fn qwen_math_owner(input:*const f64,len:usize,row:usize,output:*mut f32)->f32{assert_eq!(len,1);assert!(output.is_null());(*input as f32)+row as f32}
unsafe extern "C"{static qwen_logit_entries:[unsafe extern "C" fn(*const f64,usize)->f32;2];}
use std::io::Write;fn main(){let input=1.25f64;for entry in unsafe{&qwen_logit_entries}{let value=unsafe{entry(&input,1)};std::io::stdout().write_all(&value.to_le_bytes()).unwrap();}}''')
            env=dict(os.environ,QWEN_ENTRY_ASSEMBLY=str(folder/'probe.s'),QWEN_ENTRY_COUNT='2')
            helper=Path(__file__).with_name('qwen_multi_entry_linker.py').resolve()
            subprocess.run(['rustc','--edition=2021','--emit=asm,link','-C','codegen-units=1','-C','panic=abort','-C','code-model=large','-C','linker='+str(helper),str(source),'-o',str(binary)],env=env,capture_output=True,check=True)
            result=subprocess.run([str(binary)],capture_output=True,check=True)
            self.assertEqual(result.stdout,struct.pack('<ff',1.25,2.25))


if __name__=='__main__':unittest.main()

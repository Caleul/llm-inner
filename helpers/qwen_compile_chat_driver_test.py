"""Chat control-flow ABI fixture only, never a sampling/model reference."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from qwen_compile_chat_driver import emit

class ChatDriverTests(unittest.TestCase):
    def test_complete_call_sequence_stops_at_eos_with_fixed_options(self):
        fixture=r'''
const MAX_NEW_TOKENS:usize=8;const EXCLUSIVE_CONTEXT_LIMIT:usize=4;
const EOS_TOKEN_IDS:&[u32]=&[9];
struct FrozenSamplingKey(usize);impl FrozenSamplingKey{fn new()->Self{Self(0)}}
fn encode_prompt(input:&str)->Result<Vec<u32>,String>{assert_eq!(input,"texto");Ok(vec![1])}
fn lookup_embeddings(ids:&[u32])->Result<Vec<f32>,String>{Ok(ids.iter().map(|&id|id as f32).collect())}
fn predict_all(x:&[f32])->Result<Vec<f32>,()>{assert!(x.len()<EXCLUSIVE_CONTEXT_LIMIT);Ok(vec![x.len() as f32])}
fn sample_next_token(x:&[f32],key:&mut FrozenSamplingKey)->Result<u32,String>{key.0+=1;assert_eq!(x[0],key.0 as f32);Ok(if key.0==3{9}else{key.0 as u32+1})}
fn decode_generated(ids:&[u32])->Result<String,String>{assert_eq!(ids,&[2,3]);Ok("saida".to_owned())}
'''
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'chat.rs';path.write_text(fixture+emit()+'\nfn main(){run_compiled_chat()}\n');binary=Path(root)/'chat'
            subprocess.run(['rustc','--edition=2021',str(path),'-o',str(binary)],check=True,capture_output=True)
            result=subprocess.run([str(binary)],input=b'texto',capture_output=True,check=True)
            self.assertEqual(result.stdout,b'saida')
            metrics=[line for line in result.stderr.decode().splitlines() if line.startswith('QWEN_CHAT_METRICS|')]
            self.assertEqual(len(metrics),1)
            fields=metrics[0].split('|')
            self.assertEqual(fields[1:4],['1','3','2'])
            self.assertEqual(len(fields),9)
            self.assertTrue(all(float(value)>=0 for value in fields[4:]))
            sampler=next(line for line in fixture.splitlines() if line.startswith('fn sample_next_token'))
            path.write_text(fixture.replace(sampler,'')+emit()+'\nfn main(){run_compiled_chat()}\n')
            missing=subprocess.run(['rustc','--edition=2021',str(path),'-o',str(Path(root)/'missing')],capture_output=True)
            self.assertNotEqual(missing.returncode,0)
            self.assertIn(b'sample_next_token',missing.stderr)
            self.assertNotIn('std::env',emit())
            self.assertIn('FrozenSamplingKey::new()',emit())

    def test_context_cap_and_eos_stop_before_invalid_specialization(self):
        fixture=r'''
const MAX_NEW_TOKENS:usize=2;const EXCLUSIVE_CONTEXT_LIMIT:usize=4;
const EOS_TOKEN_IDS:&[u32]=&[9];
struct FrozenSamplingKey(usize);impl FrozenSamplingKey{fn new()->Self{Self(0)}}
fn encode_prompt(input:&str)->Result<Vec<u32>,String>{match input{"context"=>Ok(vec![1,1,1]),"cap"=>Ok(vec![1]),"eos"=>Ok(vec![0]),_=>Err("invalid input".to_owned())}}
fn lookup_embeddings(ids:&[u32])->Result<Vec<f32>,String>{assert!(ids.len()<EXCLUSIVE_CONTEXT_LIMIT);Ok(ids.iter().map(|&id|id as f32).collect())}
fn predict_all(x:&[f32])->Result<Vec<f32>,()>{assert!(x.len()<EXCLUSIVE_CONTEXT_LIMIT);Ok(vec![x[0]])}
fn sample_next_token(x:&[f32],key:&mut FrozenSamplingKey)->Result<u32,String>{key.0+=1;assert!(key.0<=MAX_NEW_TOKENS);Ok(if x[0]==0.0{9}else{7})}
fn decode_generated(ids:&[u32])->Result<String,String>{Ok(ids.iter().map(|id|id.to_string()).collect::<Vec<_>>().join(","))}
'''
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'chat.rs';binary=Path(root)/'chat'
            path.write_text(fixture+emit()+'\nfn main(){assert_eq!(generate_text("cap").unwrap(),"7,7");assert_eq!(generate_text("cap").unwrap(),"7,7");run_compiled_chat()}\n')
            subprocess.run(['rustc','--edition=2021',str(path),'-o',str(binary)],check=True,capture_output=True)
            for text,expected in ((b'context',b'7'),(b'cap',b'7,7'),(b'eos',b'')):
                result=subprocess.run([str(binary)],input=text,capture_output=True,check=True)
                self.assertEqual(result.stdout,expected)
            invalid=subprocess.run([str(binary)],input=b'invalid',capture_output=True)
            self.assertEqual(invalid.returncode,1);self.assertIn(b'invalid input',invalid.stderr)

if __name__=='__main__':unittest.main()

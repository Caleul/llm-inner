"""Embed the full first QKV projection and original-input RMS closure."""
import argparse,json,hashlib
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_arm_closed_output import write_arm_outputs
from qwen_compiled_metal_exp import source
from qwen_embedding_input import entry
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_rms_checkpoint import pin_gamma
from qwen_self_contained_run import timed

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for key in ('checkpoint','norm','archive','output'):p.add_argument(key,type=Path)
 a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 raw=json.loads(a.norm.read_text());program=ScalarProgram(tuple(raw['inputs']),tuple(map(tuple,raw['definitions'])),tuple(raw['outputs'])).validate()
 if len(program.inputs)!=5120 or len(program.outputs)!=5120:raise ValueError('Full RMS closure required')
 with QwenQ4Checkpoint(a.checkpoint) as reader:program,gamma_certificate=pin_gamma(program,reader,'language_model.model.layers.0.input_layernorm.weight')
 cpu=a.output/'norm.rs';emission=write_arm_outputs(cpu,program,joint=True,hardware_boundaries=True,code_blob=True)
 cpu_text=cpu.read_text();body=cpu_text[cpu_text.index('pub fn predict_all_logits'):]
 body=body[:body.rfind('result}')].replace('pub fn predict_all_logits(input:&[f64])->[f64;5120]','pub fn predict_qkv(input:&[f64])->Vec<f32>')
 body=body.replace('assert_eq!(input.len(),5120);','assert_eq!(input.len(),5120);'+entry(5120),1)
 body+='let normalized=['+','.join(f'result[{i}] as f32' for i in range(5120))+'];unsafe{let input=&normalized[..];'
 template=source(a.archive).replace('v_Expfloat32float32','qwen_fixed_qmv')
 declarations=template[:template.index('unsafe fn evaluate')].replace('use std::io::{Read,Write};','')
 gpu=template[template.index('    let pool='):template.index('\nfn main()')]
 gpu=gpu[:gpu.rfind('}')]
 gpu=gpu.replace('    assert!(input.len()<=u32::MAX as usize);let count=input.len() as u32;','')
 gpu=gpu.replace('let outgoing=send_length(device,sel("newBufferWithLength:options:"),bytes,0);','let outgoing=send_length(device,sel("newBufferWithLength:options:"),10240*4,0);')
 prefix='language_model.model.layers.0.linear_attn.in_proj_qkv'
 buffers=[]
 with QwenQ4Checkpoint(a.checkpoint) as reader:
  for index,suffix in enumerate(('weight','scales','biases'),1):
   data,start,info=reader.tensors[prefix+'.'+suffix];length=info['data_offsets'][1]-info['data_offsets'][0]
   path=a.output/(suffix+'.bin');path.write_bytes(data[start:start+length])
   if info['shape']!=[10240,640 if index==1 else 80]:raise ValueError('Checkpoint geometry mismatch')
   name=f'coeff{index}';buffers.append(name)
   declaration=f'let {name}_bytes=include_bytes!({json.dumps(str(path.resolve()))});let {name}=send_bytes(device,sel("newBufferWithBytes:length:options:"),{name}_bytes.as_ptr() as *const c_void,{name}_bytes.len(),0);assert!(!{name}.is_null());\n'
   gpu=gpu.replace('    let command=',declaration+'    let command=',1)
 binding=''.join(f'send_buffer(encoder,sel("setBuffer:offset:atIndex:"),{name},0,{i});' for i,name in enumerate(buffers,1))
 gpu=gpu.replace('outgoing,0,1','outgoing,0,4')
 begin=gpu.index('    send_set_bytes(encoder');end=gpu.index('    send_dispatch(encoder',begin)
 gpu=gpu[:begin]+binding+'\n'+gpu[end:]
 gpu=gpu.replace('width:input.len()','width:10240*32').replace('width:256','width:32')
 gpu=gpu.replace('as *const f32,input.len()','as *const f32,10240')
 gpu=gpu.replace('[incoming,outgoing,queue', '[coeff1,coeff2,coeff3,incoming,outgoing,queue')
 rust=a.output/'qkv.rs';rust.write_text(declarations+body+gpu+'}}\nuse std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%(5120*4),0);for row in b.chunks_exact(5120*4){let x:Vec<f64>=row.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap()) as f64).collect();let y=predict_qkv(&x);let mut out=Vec::new();for v in y{out.extend_from_slice(&v.to_le_bytes());}std::io::stdout().write_all(&out).unwrap();}}')
 _,compile_report=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(a.output/'qkv')],stderr_path=a.output/'compile.log',timeout=900)
 report={'wholeModelAdmitted':False,'scope':'All10240 first QKV coordinates, original5120 embedding inputs, one-position QMV','runtimeShaderCompilation':False,'inputGammaCertificate':gamma_certificate,'emission':emission,'compile':compile_report}
 (a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()

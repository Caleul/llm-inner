"""Own all48 RMS/gating heads with compiled Metal F32 sigmoid.

Component inputs are attention output and Z; embedding dependency closure
must be composed separately before admitting any final logit function.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from tree_sitter import Language,Parser
import tree_sitter_rust
from qwen_arm_store_output import write_arm_store_output
from qwen_compiled_metal_exp import source as metal_source
from qwen_self_contained_run import timed


def digest(path):
    checksum=hashlib.sha256()
    with path.open('rb') as stream:
        while block:=stream.read(1024*1024):checksum.update(block)
    return checksum.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('norm_store',type=Path);parser.add_argument('library',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--cache-pipeline',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    program_path=args.norm_store/'program.json';database=args.norm_store/'compiler.sqlite'
    program_bytes=program_path.read_bytes();program_hash=hashlib.sha256(program_bytes).hexdigest();database_hash=digest(database)
    program=json.loads(program_bytes)
    if len(program['inputs'])!=6144 or len(program['outputs'])!=6144:raise ValueError('Complete48-head component required')
    rust=args.output/'gated-norm.rs'
    emission=write_arm_store_output(rust,database,program['outputs'])
    if digest(program_path)!=program_hash or digest(database)!=database_hash:raise RuntimeError('Compiler descriptor/state changed during emission; candidate not admitted')
    cpu=rust.read_text();position=cpu.rfind('result}')
    if position<0:raise ValueError('Missing owning result boundary')
    cpu=cpu[:position].replace('pub fn predict_all_logits','pub fn predict_gated_norm')
    # The first6144 values retain exactly the compiled norm interface; Z is
    # the second6144 inputs and enters the same owning function's math.
    cpu=cpu.replace('assert_eq!(input.len(),6144);','assert_eq!(input.len(),12288);')
    native=metal_source(args.library,'sigmoid',cache_pipeline=args.cache_pipeline);encoded=native.encode()
    tree=Parser(Language(tree_sitter_rust.language())).parse(encoded)
    function=next(n for n in tree.root_node.children if n.type=='function_item' and encoded[n.child_by_field_name('name').start_byte:n.child_by_field_name('name').end_byte]==b'evaluate')
    body=function.child_by_field_name('body');gpu=encoded[body.start_byte+1:body.end_byte-1].decode().replace('    if input.is_empty(){return Vec::new();}','')
    declarations=native[:function.start_byte].replace('use std::io::{Read,Write};','')
    declarations=re.sub(r'unsafe fn (sel|class|string|error_text)',r'#[inline(always)]\nunsafe fn \1',declarations)
    cpu+='let z=['+','.join(f'input[{6144+i}] as f32' for i in range(6144))+'];\n'
    cpu+='let sigmoid=unsafe{let input=&z[..];'+gpu+'};\n'
    cpu+='let saved:u64;unsafe{core::arch::asm!("mrs {saved},fpcr","msr fpcr,{mode}",saved=out(reg) saved,mode=in(reg) 0x03000000u64);}\n'
    cpu+='let mut output=[0.0f64;6144];\n'
    for i in range(6144):
        cpu+=f'{{let silu=z[{i}]*sigmoid[{i}];let product=silu*(result[{i}] as f32);let word=product.to_bits();output[{i}]=f32::from_bits(word.wrapping_add(32767+((word>>16)&1))&0xffff0000) as f64;}}\n'
    cpu+='unsafe{core::arch::asm!("msr fpcr,{saved}",saved=in(reg) saved);}output}\n'
    source=declarations+cpu.replace('#![allow(warnings)]','')
    source+='use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%(12288*4),0);for row in b.chunks_exact(12288*4){let input:Vec<f64>=row.chunks_exact(4).map(|x|f32::from_le_bytes(x.try_into().unwrap()) as f64).collect();let ys=predict_gated_norm(&input);let mut out=Vec::new();for y in ys{out.extend_from_slice(&y.to_le_bytes());}std::io::stdout().write_all(&out).unwrap();}}'
    rust.write_text(source)
    report={'scope':'All48 gated RMS heads from h and Z component inputs; not original embedding closure or whole model',
        'wholeModelAdmitted':False,'emission':emission,'programSha256':program_hash,'compilerStateSha256':database_hash,'shaderSourceCompiledAtRuntime':False,'immutableSystemPipelineCached':args.cache_pipeline,'persistentActivationCache':False,
        'sourceSha256':hashlib.sha256(source.encode()).hexdigest(),'librarySha256':hashlib.sha256(args.library.read_bytes()).hexdigest()}
    (args.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')
    _,report['compile']=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(args.output/'gated-norm')],stderr_path=args.output/'compile.log',timeout=900)
    (args.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

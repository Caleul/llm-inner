"""Compose all first-layer g/beta from embeddings with embedded Metal exp.

CPU dependency closure is incorporated inside the owning prediction function.
Only the exp primitive uses the linked system Metal execution interface.
This is a one-position first-layer component, never whole-model admission.
"""
import argparse
import hashlib
import json
import re
import sqlite3
import struct
from pathlib import Path
from tree_sitter import Language,Parser
import tree_sitter_rust
from qwen_compile_store import CompileStore
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_stream_projection import GlobalProducers
from qwen_arm_store_output import write_arm_store_output
from qwen_compiled_metal_exp import source as metal_source
from qwen_self_contained_run import timed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path);parser.add_argument('prefix_store',type=Path)
    parser.add_argument('exp_binary',type=Path);parser.add_argument('library',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    database=args.prefix_store/'compiler.sqlite';bindings=json.loads((args.prefix_store/'bindings.json').read_text())
    if len(bindings['outputs'])!=96:raise ValueError('Complete48-head prefix required')
    with QwenQ4Checkpoint(args.checkpoint) as reader:
        words=[reader.stored('language_model.model.layers.0.linear_attn.A_log',h) for h in range(48)]
    encoded=b''.join(struct.pack('<I',word<<16) for word in words)
    data,metrics=timed([str(args.exp_binary.resolve())],data=encoded,stderr_path=args.output/'coefficient.log',timeout=180)
    coefficients=struct.unpack('<48f',data)
    with sqlite3.connect(database) as db:metadata=json.loads(db.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])
    with CompileStore(database,metadata['inputs'],metadata['provenance']) as store:
        builder=GlobalProducers(store,())
        with store.db:
            products=tuple(builder.multiply(repr(-value),bindings['outputs'][h]) for h,value in enumerate(coefficients))
        outputs=products+tuple(bindings['outputs'][48:])
    rust=args.output/'gate.rs';emission=write_arm_store_output(rust,database,outputs)
    cpu=rust.read_text();position=cpu.rfind('result}')
    if position<0:raise ValueError('Missing owning result boundary')
    cpu=cpu[:position].replace('pub fn predict_all_logits','pub fn predict_gates')
    native=metal_source(args.library);encoded_source=native.encode()
    tree=Parser(Language(tree_sitter_rust.language())).parse(encoded_source)
    function=next(node for node in tree.root_node.children if node.type=='function_item' and encoded_source[node.child_by_field_name('name').start_byte:node.child_by_field_name('name').end_byte]==b'evaluate')
    body=function.child_by_field_name('body');gpu=encoded_source[body.start_byte+1:body.end_byte-1].decode()
    gpu=gpu.replace('    if input.is_empty(){return Vec::new();}','')
    declarations=native[:function.start_byte]
    declarations=declarations.replace('use std::io::{Read,Write};','')
    declarations=re.sub(r'unsafe fn (sel|class|string|error_text)',r'#[inline(always)]\nunsafe fn \1',declarations)
    cpu+='let products=['+','.join(f'result[{h}] as f32' for h in range(48))+'];\n'
    cpu+='let gates=unsafe{let input=&products[..];'+gpu+'};\n'
    cpu+='['+','.join([f'gates[{h}] as f64' for h in range(48)]+[f'result[{h}]' for h in range(48,96)])+']}\n'
    source=declarations+cpu.replace('#![allow(warnings)]','')
    source+='use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%(5120*4),0);for row in b.chunks_exact(5120*4){let input:Vec<f64>=row.chunks_exact(4).map(|x|f32::from_le_bytes(x.try_into().unwrap()) as f64).collect();let values=predict_gates(&input);let mut out=Vec::new();for y in values{out.extend_from_slice(&y.to_le_bytes());}std::io::stdout().write_all(&out).unwrap();}}'
    rust.write_text(source)
    report={'scope':'All48 first-layer decay and beta heads from original embeddings, one position; not whole model',
        'wholeModelAdmitted':False,'emission':emission,'derivedCoefficientWords':list(struct.unpack('<48I',data)),
        'aLogBf16Words':words,'coefficientDerivation':metrics,'shaderSourceCompiledAtRuntime':False,
        'systemFrameworks':['Metal','Foundation','objc'],'inputOnlyDependencyClosure':True,
        'sourceSha256':hashlib.sha256(source.encode()).hexdigest()}
    (args.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')
    _,report['compile']=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(args.output/'gate')],stderr_path=args.output/'compile.log',timeout=900)
    (args.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

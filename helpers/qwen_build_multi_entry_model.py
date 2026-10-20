"""Compile all original-embedding scalar entries and the owning joint call.

The scalar entries bind their own row and enter one local complete decoder
instruction region. No entry consumes another entry's activations. This
candidate still covers one position only and requires executable parity.
"""
import argparse
import hashlib
import json
from pathlib import Path
from qwen_executable_payload import layout,incorporate,reuse_payload,incorporated_files
from qwen_self_contained_run import timed


def bind_final(text):
    start=text.rfind('let outputs=unsafe{let input=&normalized[..];')
    end=text.index('\nuse std::io::{Read,Write};fn main()',start)
    final=text[start:end]
    substitutions={
        'let outputs=unsafe{let input=&normalized[..];':
            'let output_count=if bound_row==248320{248320}else{1};let selected_row=if bound_row==248320{0}else{bound_row};let outputs=unsafe{let input=&normalized[..];',
        '248320*4,0)':'output_count*4,0)',
        'Size{width:248320*32,height:1,depth:1}':'Size{width:output_count*32,height:1,depth:1}',
        'as *const f32,248320)':'as *const f32,output_count)',
        'coeff1,0,1)':'coeff1,selected_row*2560,1)',
        'coeff2,0,2)':'coeff2,selected_row*160,2)',
        'coeff3,0,3)':'coeff3,selected_row*160,3)',
        'stage_output}':
            'if !joint_output.is_null(){assert_eq!(bound_row,248320);std::ptr::copy_nonoverlapping(stage_output.as_ptr(),joint_output,stage_output.len());}stage_output[0]}',
    }
    for old,new in substitutions.items():
        if final.count(old)!=1:raise ValueError('Ambiguous final producer '+old)
        final=final.replace(old,new,1)
    marker='pub fn predict_prefix(input:&[f64])->Vec<f32>{'
    replacement='#[no_mangle]\npub unsafe extern "C" fn qwen_math_owner(input_ptr:*const f64,input_len:usize,bound_row:usize,joint_output:*mut f32)->f32{assert!(bound_row<=248320);let input=std::slice::from_raw_parts(input_ptr,input_len);'
    if text.count(marker)!=1:raise ValueError('One original-embedding owner required')
    return (text[:start]+final).replace(marker,replacement,1)


HARNESS=r'''
unsafe extern "C"{static qwen_logit_entries:[unsafe extern "C" fn(*const f64,usize)->f32;248320];}
use std::io::{Read,Write};fn main(){
let args:Vec<String>=std::env::args().skip(1).collect();
let selected:Vec<usize>=if args.is_empty(){Vec::new()}else{assert_eq!(args.len(),2);assert_eq!(args[0],"--logits");args[1].split(',').map(|v|{let row:usize=v.parse().unwrap();assert!(row<248320);row}).collect()};
let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%(5120*4),0);
for row in b.chunks_exact(5120*4){let input:Vec<f64>=row.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap()) as f64).collect();
let started=std::time::Instant::now();
let output=if selected.is_empty(){let mut output=vec![0.0f32;248320];let owner=std::hint::black_box(qwen_math_owner as unsafe extern "C" fn(*const f64,usize,usize,*mut f32)->f32);unsafe{owner(input.as_ptr(),input.len(),248320,output.as_mut_ptr());}output}else{selected.iter().map(|&index|unsafe{qwen_logit_entries[index](input.as_ptr(),input.len())}).collect()};
eprintln!("{{\"forwardSeconds\":{}}}",started.elapsed().as_secs_f64());
let mut out=Vec::new();for v in output{out.extend_from_slice(&v.to_le_bytes());}std::io::stdout().write_all(&out).unwrap();}}
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','output','base'):p.add_argument(key,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    meta=json.loads((a.source/'emission.json').read_text());raw=(a.source/'prefix.rs').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=meta['sourceSha256'] or meta['outputCoordinates']!=248320:
        raise ValueError('Complete verified all-logit source required')
    records,size=layout(meta['nativeConstants'])
    if len(records)!=1491:raise ValueError('All projection constants required')
    text,count=incorporate(raw.decode(),records,size)
    text=bind_final(text)+HARNESS
    source=a.output/'prefix.rs';source.write_text(text)
    files=incorporated_files(text)
    meta.update(sourceSha256=hashlib.sha256(text.encode()).hexdigest(),status='emitted-only',
        scope='All248320 original-embedding scalar entry functions and owning joint call; one position only, executable parity required',
        wholeModelAdmitted=False,independentEntries=248320,measureForwards=True,
        immutableConstantAddresses=count,incorporatedCompileTimeFiles=files,
        instructionSharing=True,activationSharingAcrossCalls=False,
        externalInferenceOwnerExported=False)
    report=a.output/'emission.json';report.write_text(json.dumps(meta,indent=2)+'\n')
    helper=Path(__file__).with_name('qwen_multi_entry_linker.py').resolve()
    command=['env','QWEN_ENTRY_ASSEMBLY='+str((a.output/'prefix.s').resolve()),'QWEN_ENTRY_COUNT=248320',
        'rustc','--edition=2021','--cap-lints','allow','--emit=asm,link',
        '-C','codegen-units=1','-C','panic=abort','-C','code-model=large',
        '-C','linker='+str(helper),str(source),'-o',str(a.output/'prefix')]
    try:
        _,metrics=timed(command,stderr_path=a.output/'compile.log',timeout=1800)
        if incorporated_files(text)!=files:raise ValueError('Incorporated math changed during compilation')
        payload=reuse_payload(a.output/'prefix',records,size,a.base)
        meta.update(status='compiled-unvalidated',compile=metrics,ownExecutablePayload=payload)
    except Exception as error:
        meta.update(status='compile-failed',error=str(error));raise
    finally:report.write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps({'status':meta['status'],'entries':248320,'compile':metrics,'payload':payload}))


if __name__=='__main__':main()

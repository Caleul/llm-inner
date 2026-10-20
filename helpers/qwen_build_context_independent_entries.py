"""Bind every scalar output to the complete fixed-N mathematical instruction region."""
import argparse,json,re
from pathlib import Path
from tree_sitter import Language,Parser
import tree_sitter_rust
from qwen_self_contained_run import digest,timed
from qwen_context_payload import prepare,finish
from qwen_inline_stage_compilation import audit_file
from qwen_audit_independent_entries import audit as audit_machine_entries
from qwen_multi_entry_math import audit_entries


def bind_source(text,n):
    raw=text.encode();tree=Parser(Language(tree_sitter_rust.language())).parse(raw)
    if tree.root_node.has_error:raise ValueError('Complete Rust source required')
    nodes={}
    for node in tree.root_node.named_children:
        if node.type=='function_item':
            name=node.child_by_field_name('name');nodes[raw[name.start_byte:name.end_byte].decode()]=node
    node=nodes['predict_vectors'];body=node.child_by_field_name('body');math=raw[body.start_byte+1:body.end_byte-1].decode()
    count=n*5120
    math=re.sub(r'let mut trace=Vec::with_capacity\(\d+\);','',math)
    math=math.replace('trace.extend_from_slice(&stage_output);','').replace('trace.extend_from_slice(&logits);trace','logits')
    if math.endswith('batch.read(&stage_output)}') and '__qwen_compile_stage_64(&stage_output,own_payload,&batch);' in math:
        # Keep the entire closed GPU call, including its local resource lifetime,
        # before the same copy/coordinate-selection tail as the CPU transport.
        math='let logits={'+math+'};logits'
    if not math.endswith('logits'):raise ValueError('Complete all-logit owner required')
    math=math[:-len('logits')]+'''assert_eq!(logits.len(),248320);if !joint_output.is_null(){assert_eq!(bound_row,248320);std::ptr::copy_nonoverlapping(logits.as_ptr(),joint_output,248320);logits[0]}else{assert!(bound_row<248320);logits[bound_row]}'''
    owner='#[no_mangle]pub unsafe extern "C" fn qwen_math_owner(input_ptr:*const f32,input_len:usize,bound_row:usize,joint_output:*mut f32)->f32{assert_eq!(input_len,'+str(count)+');let input=std::slice::from_raw_parts(input_ptr,input_len);'+math+'}'
    replacements=[(node.start_byte,node.end_byte,owner),(nodes['main'].start_byte,nodes['main'].end_byte,'')]
    for start,end,replacement in sorted(replacements,reverse=True):raw=raw[:start]+replacement.encode()+raw[end:]
    # The old main's std::io import already supplies Read and Write.
    harness=r'''unsafe extern "C"{static qwen_logit_entries:[unsafe extern "C" fn(*const f32,usize)->f32;248320];}
fn main(){let args:Vec<String>=std::env::args().skip(1).collect();let selected:Vec<usize>=if args.is_empty(){Vec::new()}else{assert_eq!(args.len(),2);assert_eq!(args[0],"--logits");args[1].split(',').map(|v|{let row:usize=v.parse().unwrap();assert!(row<248320);row}).collect()};let mut bytes=Vec::new();std::io::stdin().read_to_end(&mut bytes).unwrap();assert_eq!(bytes.len()%(COUNT*4),0);for tile in bytes.chunks_exact(COUNT*4){let input:Vec<f32>=tile.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();let started=std::time::Instant::now();let output=if selected.is_empty(){let mut output=vec![0.0f32;248320];let owner=std::hint::black_box(qwen_math_owner as unsafe extern "C" fn(*const f32,usize,usize,*mut f32)->f32);unsafe{owner(input.as_ptr(),input.len(),248320,output.as_mut_ptr());}output}else{selected.iter().map(|&row|unsafe{qwen_logit_entries[row](input.as_ptr(),input.len())}).collect()};eprintln!("{{\"forwardSeconds\":{}}}",started.elapsed().as_secs_f64());let mut result=Vec::with_capacity(output.len()*4);for value in output{result.extend_from_slice(&value.to_le_bytes());}std::io::stdout().write_all(&result).unwrap();}}'''.replace('COUNT',str(count))
    return raw.decode()+harness


def load_context_source(folder,base_path):
    """Load pinned complete producers, preserving their executable ROM layout."""
    meta=json.loads((folder/'emission.json').read_text());raw=folder/'context-math.rs'
    if meta['status']!='compiled-unvalidated' or not meta['sourceIsCompilerIntermediate']:raise ValueError('Pinned compiled context producer required')
    if meta['rawSourceSha256'] is None and meta.get('immutableOwnRomGpuViews'):
        from qwen_executable_payload import layout
        proof=json.loads((folder/'actual-native-replay/result.json').read_text());base=json.loads((base_path.parent/'emission.json').read_text())
        if digest(folder/'context.rs')!=meta['sourceSha256'] or proof['divergences'] or proof['binarySha256']!=meta['binarySha256'] or proof['positions']!=meta['positions'] or base['checkpointConfigSha256']!=meta['checkpointConfigSha256']:raise ValueError('Pinned prepared own-ROM producer and actual parent parity required')
        records,size=layout(base['nativeConstants']);payload=meta['payload']
        if size!=payload['payloadBytes']:raise ValueError('Prepared coefficient addresses belong to another payload')
        text=(folder/'context.rs').read_text()
    else:
        if digest(raw)!=meta['rawSourceSha256']:raise ValueError('Pinned raw compiled context producer required')
        text,records,size,payload=prepare(raw.read_text(),base_path)
    return text,records,size,payload,meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','base','output'):p.add_argument(key,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    text,records,size,payload,meta=load_context_source(a.source,a.base)
    text=bind_source(text,meta['positions'])
    from qwen_reduce_owned_borrows import reduce
    if meta.get('candidateGpuSynchronizations')==1 and 'struct OwnedGpuView' in text:
        borrow={'applied':False,'reason':'Ephemeral GPU views replace host Vec input slices; CPU borrow lowering is inapplicable'}
    else:text,borrow=reduce(text)
    source=a.output/'context.rs';source.write_text(text);binary=a.output/'context'
    report={**meta,'status':'emitted-unvalidated','scope':'Every independent input-only entry and joint all-logit call, fixed context only; executable parity separately required','outputCoordinates':248320,'traceBoundaries':False,'sourceSha256':digest(source),'rawSourceSha256':None,'payload':payload,'ownedBorrowReduction':borrow,'independentEntries':248320,'instructionSharing':True,'activationSharingAcrossCalls':False,'independentHeadStrategy':'Native fixed-N complete projection, locally select bound row; no projection reduction claimed'}
    report.pop('binarySha256',None);report.pop('ownExecutablePayload',None)
    path=a.output/'emission.json';path.write_text(json.dumps(report,indent=2)+'\n')
    helper=Path(__file__).with_name('qwen_multi_entry_linker.py').resolve()
    command=['env','QWEN_ENTRY_ASSEMBLY='+str(source.with_suffix('.s').resolve()),'QWEN_ENTRY_COUNT=248320','rustc','--edition=2021','--cap-lints','allow','--emit=asm,link','-Ccodegen-units=1','-Cpanic=abort','-Copt-level=0','-Ccode-model=large','-Clinker='+str(helper),str(source),'-o',str(binary)]
    try:
        _,metrics=timed(command,stderr_path=a.output/'compile.log',timeout=1800)
        report.update(status='compiled-machine-audit-pending',compile=metrics)
        path.write_text(json.dumps(report,indent=2)+'\n')
        report['stageElimination']=audit_file(source.with_suffix('.s'),65,source=text)
        report['entryAssemblyAudit']=audit_entries(source.with_name('context-entries.s').read_text(),248320)
        report['entryMachineAudit']=audit_machine_entries(binary)
        report.update(status='compiled-unvalidated',ownExecutablePayload=finish(binary,records,size,a.base),binarySha256=digest(binary))
    except Exception as error:
        report.update(status='compile-or-audit-failed',error=str(error));raise
    finally:path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'positions':report['positions'],'entries':248320,'compile':metrics}))

if __name__=='__main__':main()

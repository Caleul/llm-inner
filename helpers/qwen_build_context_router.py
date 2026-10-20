"""Link actual fixed-N full-model calculations and every independent scalar entry."""
import argparse,json
from pathlib import Path
from qwen_self_contained_run import digest,timed
from qwen_build_context_independent_entries import bind_source,load_context_source
from qwen_context_payload import prepare,finish
from qwen_context_specialization import direct_router
from qwen_inline_stage_compilation import audit_file
from qwen_audit_independent_entries import audit as audit_entries


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('base',type=Path);p.add_argument('output',type=Path);p.add_argument('--lengths',type=int,nargs='+',required=True);p.add_argument('--share-immutable-weights',action='store_true');p.add_argument('--source-subdir',default='compiled-trace');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if len(set(a.lengths))!=len(a.lengths):raise ValueError('Distinct fixed lengths required')
    modules=[];bindings={};sources={};weight_sharing={};records=None;size=None;config=None
    from tree_sitter import Language,Parser
    import tree_sitter_rust
    from qwen_reduce_owned_borrows import reduce
    for n in sorted(a.lengths):
        folder=a.root/f'n{n}'/a.source_subdir
        text,next_records,next_size,payload,m=load_context_source(folder,a.base)
        if m['positions']!=n:raise ValueError('Pinned complete fixed context required')
        if records is not None and (next_records!=records or next_size!=size):raise ValueError('Specializations use different executable coefficient layouts')
        records,size=next_records,next_size
        if config is not None and config!=m['checkpointConfigSha256']:raise ValueError('Checkpoint differs between specializations')
        config=m['checkpointConfigSha256'];text=bind_source(text,n)
        encoded=text.encode();tree=Parser(Language(tree_sitter_rust.language())).parse(encoded)
        cuts=[]
        for node in tree.root_node.named_children:
            if node.type=='function_item' and encoded[node.child_by_field_name('name').start_byte:node.child_by_field_name('name').end_byte]==b'main':cuts.append((node.start_byte,node.end_byte))
            if node.type=='foreign_mod_item' and b'qwen_logit_entries' in encoded[node.start_byte:node.end_byte]:cuts.append((node.start_byte,node.end_byte))
        if len(cuts)!=2:raise ValueError('One temporary harness and entry declaration required')
        for start,end in sorted(cuts,reverse=True):encoded=encoded[:start]+encoded[end:]
        text=encoded.decode().replace('qwen_math_owner',f'qwen_n{n}_math_owner')
        if a.share_immutable_weights:
            from qwen_share_context_weights import share
            text,weight_sharing[n]=share(text,records)
        if not (m.get('candidateGpuSynchronizations')==1 and 'struct OwnedGpuView' in text):text,_=reduce(text)
        sources[n]=text;modules.append(f'mod fixed_n{n}{{'+text+'}\n')
        bindings[n]=(f'joint_n{n}',f'qwen_n{n}_logit_entries')
    router,coverage=direct_router(bindings)
    externs=[]
    for n in sorted(a.lengths):
        externs.append(f'unsafe extern "C"{{static qwen_n{n}_logit_entries:[LogitEntry;248320];fn qwen_n{n}_joint_region(input:*const f32,len:usize,row:usize,output:*mut f32)->f32;}}fn joint_n{n}(input:&[f32])->Vec<f32>{{let mut output=vec![0.0;248320];unsafe{{qwen_n{n}_joint_region(input.as_ptr(),input.len(),248320,output.as_mut_ptr());}}output}}')
    harness=r'''use std::io::{Read,Write};fn main(){let args:Vec<String>=std::env::args().skip(1).collect();assert!(args.len()==1||args.len()==3);let n:usize=args[0].parse().unwrap();let row=if args.len()==3{assert_eq!(args[1],"--logit");Some(args[2].parse::<usize>().unwrap())}else{None};let mut bytes=Vec::new();std::io::stdin().read_to_end(&mut bytes).unwrap();assert!(n>0&&n<262144);assert_eq!(bytes.len()%(n*5120*4),0);for tile in bytes.chunks_exact(n*5120*4){let input:Vec<f32>=tile.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();let start=std::time::Instant::now();let result=match row{Some(row)=>predict_logit(&input,row).map(|v|vec![v]),None=>predict_all(&input)};let output=match result{Ok(output)=>output,Err(error)=>{eprintln!("{:?}",error);std::process::exit(2)}};eprintln!("{{\"forwardSeconds\":{}}}",start.elapsed().as_secs_f64());let mut result=Vec::with_capacity(output.len()*4);for value in output{result.extend_from_slice(&value.to_le_bytes());}std::io::stdout().write_all(&result).unwrap();}}'''
    from qwen_share_context_weights import declaration
    shared=declaration(len(records)) if a.share_immutable_weights else ''
    source=a.output/'context.rs';source.write_text(shared+''.join(modules)+router+''.join(externs)+harness);binary=a.output/'context'
    report={'status':'emitted-unvalidated','scope':'Actual fixed-context direct router and all independent entries; partial length coverage, numerical admission separate','routing':coverage,'sourceSubdirectory':a.source_subdir,'checkpointConfigSha256':config,'sourceSha256':digest(source),'runtimeGenericLayerLoop':False,'persistentActivationCache':False,'absentEmbeddingPadding':False,'independentEntriesPerLength':248320,'immutableWeightBufferSharingPerLength':weight_sharing,'immutableWeightBuffersSharedAcrossLengths':a.share_immutable_weights}
    path=a.output/'emission.json';path.write_text(json.dumps(report,indent=2)+'\n')
    helper=Path(__file__).with_name('qwen_context_router_linker.py').resolve()
    command=['env','QWEN_CONTEXT_ASSEMBLY='+str(source.with_suffix('.s').resolve()),'QWEN_CONTEXT_BINDINGS='+json.dumps(sorted(a.lengths)),'rustc','--edition=2021','--cap-lints','allow','--emit=asm,link','-Ccodegen-units=1','-Cpanic=abort','-Copt-level=0','-Ccode-model=large','-Clinker='+str(helper),str(source),'-o',str(binary)]
    try:
        _,metrics=timed(command,stderr_path=a.output/'compile.log',timeout=1800);report.update(status='compiled-machine-audit-pending',compile=metrics);path.write_text(json.dumps(report,indent=2)+'\n')
        report['stageEliminationPerLength']={str(n):audit_file(source.with_suffix('.s'),65,source=text) for n,text in sources.items()};report['entryMachineAuditPerLength']={str(n):audit_entries(binary,namespace=f'qwen_n{n}') for n in a.lengths}
        report.update(status='compiled-unvalidated',ownExecutablePayload=finish(binary,records,size,a.base),binarySha256=digest(binary))
    except Exception as error:report.update(status='compile-or-audit-failed',error=str(error));raise
    finally:path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'lengths':a.lengths,'compile':metrics}))

if __name__=='__main__':main()

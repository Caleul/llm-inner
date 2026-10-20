"""Close all emitted decoder math and output head in one embedding-only function."""
import argparse,json
from pathlib import Path
from qwen_self_contained_run import digest,timed
from qwen_context_payload import prepare,finish


def body(folder,*,final=False):
    m=json.loads((folder/'emission.json').read_text());path=folder/'context.rs';text=path.read_text()
    if digest(path)!=m['sourceSha256']:raise ValueError('Emitted math changed')
    for item in m['incorporatedFiles']:
        if digest(Path(item['path']))!=item['sha256']:raise ValueError('Emitted mathematical producer changed')
    marker='pub fn predict_vectors(input:&[f32])->Vec<f32>{'
    if text.count(marker)!=1:raise ValueError('One owning mathematical body required')
    start=text.index(marker);end=len(text) if final else text.index('use std::io::{Read,Write};fn main()')
    content=text[start+len(marker):end].strip()
    if not content.endswith('}'):raise ValueError('Incomplete owning body')
    return text[:start],content[:-1],m


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('emission',type=Path);p.add_argument('base',type=Path);p.add_argument('output',type=Path);p.add_argument('--trace-boundaries',action='store_true');p.add_argument('--share-owned-arm',action='store_true');p.add_argument('--shorten-owned-borrows',action='store_true');p.add_argument('--checked-projection-reads',action='store_true');p.add_argument('--panic-abort',action='store_true');p.add_argument('--compiler-inline-stages',action='store_true');p.add_argument('--compiler-stage-opt-level',choices=('0','1'),default='0');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    progress=json.loads((a.emission/'progress.json').read_text())
    if progress['status']!='all64-emitted-unvalidated' or len(progress['layers'])!=64:raise ValueError('All64 resolved decoder bodies required')
    declarations=None;parts=[];records=[];config=None;compiler_helpers=[];n=progress['positions']
    if type(n) is not int or not 1<=n<262144:raise ValueError('Fixed supported context required before composition')
    for index in range(64):
        decl,math,m=body(a.emission/f'layer{index}'/'compiled')
        if m['layerIndex']!=index or m['positions']!=n or not m['metalElementwise']:raise ValueError('Complete ordered context math required')
        if declarations is not None and decl!=declarations:raise ValueError('Layer framework ABI differs')
        if config is not None and config!=m['checkpointConfigSha256']:raise ValueError('Layer checkpoint differs')
        declarations=decl;config=m['checkpointConfigSha256']
        if a.compiler_inline_stages:
            from qwen_inline_stage_compilation import definition
            compiler_helpers.append(definition(index,math))
            call=f'__qwen_compile_stage_{index}(input,own_payload)' if index==0 else f'__qwen_compile_stage_{index}(&stage_output[..],own_payload)'
            if index:parts.append('let next_output='+call+';drop(stage_output);let stage_output=next_output;')
            else:parts.append('let stage_output='+call+';')
        else:
            if index:parts.append('let next_output={let input=&stage_output[..];'+math+'};drop(stage_output);let stage_output=next_output;')
            else:parts.append('let stage_output={'+math+'};')
        if a.trace_boundaries:parts.append('trace.extend_from_slice(&stage_output);')
        records.append({'layerIndex':index,'sourceSha256':m['sourceSha256']})
    decl,math,m=body(a.emission/'final-output',final=True)
    if decl!=declarations or m['checkpointConfigSha256']!=config or m['finalProjectionVectorCount']!=n:raise ValueError('Complete native final projection differs')
    if a.compiler_inline_stages:
        compiler_helpers.append(definition(64,math))
        parts.append('let logits=__qwen_compile_stage_64(&stage_output[..],own_payload);')
    else:parts.append('let logits={let input=&stage_output[..];'+math+'};')
    total=n*5120;output_count=248320+(64*total if a.trace_boundaries else 0)
    prefix=f'pub fn predict_vectors(input:&[f32])->Vec<f32>{{assert_eq!(input.len(),{total});'
    if a.trace_boundaries:prefix+=f'let mut trace=Vec::with_capacity({output_count});'
    ending='trace.extend_from_slice(&logits);trace}' if a.trace_boundaries else 'logits}'
    text=declarations+prefix+''.join(parts)+ending
    harness=r'use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%(COUNT*4),0);for tile in b.chunks_exact(COUNT*4){let input:Vec<f32>=tile.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();let start=std::time::Instant::now();let output=predict_vectors(&input);eprintln!("{{\"forwardSeconds\":{}}}",start.elapsed().as_secs_f64());for v in output{std::io::stdout().write_all(&v.to_le_bytes()).unwrap();}}}'.replace('COUNT',str(total))
    text+=harness+''.join(compiler_helpers);raw=a.output/'context-math.rs';raw.write_text(text);text,payload_records,size,payload_meta=prepare(text,a.base)
    if payload_meta['checkpointConfigSha256']!=config:raise ValueError('Owning payload belongs to another checkpoint')
    sharing=None
    if a.share_owned_arm:
        from qwen_share_owned_arm import share
        text,sharing=share(text)
    borrow_reduction=None
    if a.shorten_owned_borrows:
        from qwen_reduce_owned_borrows import reduce
        text,borrow_reduction=reduce(text)
    checked_reads=None
    if a.checked_projection_reads:
        from qwen_checked_projection_reads import lower
        text,checked_reads=lower(text)
    rust=a.output/'context.rs';rust.write_text(text);binary=a.output/'context'
    report={'status':'emitted-unvalidated','scope':'All64 static decoder bodies and native fixed-N output projection from original embeddings; executable parity required','wholeModelAdmitted':False,'positions':n,'decoderLayers':64,'inputCoordinates':total,'outputCoordinates':output_count,'vocabulary':248320,'finalProjectionVectorCount':n,'traceBoundaries':a.trace_boundaries,'layers':records,'sourceSha256':digest(rust),'rawSourceSha256':digest(raw),'checkpointConfigSha256':config,'runtimeGenericLayerLoop':False,'foreignModelFunctionCalls':False,'persistentActivationCache':False,'payload':payload_meta,'ownedArmInstructionSharing':sharing,'ownedBorrowReduction':borrow_reduction,'checkedProjectionReads':checked_reads,'compilerOptions':(['-Cpanic=abort'] if a.panic_abort else [])+(['-Copt-level='+a.compiler_stage_opt_level,'-Ccodegen-units=1','--emit=asm,link'] if a.compiler_inline_stages else []),'sourceIsCompilerIntermediate':a.compiler_inline_stages}
    (a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')
    try:
        _,c=timed(['rustc',*report['compilerOptions'],'--edition=2021','--cap-lints','allow',str(rust),'-o',str(binary)],stderr_path=a.output/'compile.log',timeout=1800)
    except (RuntimeError,MemoryError,TimeoutError) as failure:
        report.update(status='compile-failed',compileFailure={'type':type(failure).__name__,'message':str(failure),'metrics':getattr(failure,'metrics',None)})
        (a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')
        raise
    if a.compiler_inline_stages:
        report.update(status='compiled-machine-audit-pending',compile=c)
        (a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')
        from qwen_inline_stage_compilation import audit
        assembly=rust.with_suffix('.s')
        report['stageElimination']=audit(assembly.read_text(),65,source=rust.read_text())
        report['finalAssemblySha256']=digest(assembly)
    report.update(status='compiled-unvalidated',compile=c,ownExecutablePayload=finish(binary,payload_records,size,a.base),binarySha256=digest(binary));(a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':report['status'],'compile':c,'outputCoordinates':output_count}))

if __name__=='__main__':main()

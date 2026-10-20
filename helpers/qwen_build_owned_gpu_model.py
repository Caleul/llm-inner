"""Compose closed fixed-N producers with call-local GPU buffers and one readback.

Temporary stage functions are forced inline and audited in the final assembly.
This candidate retains the original full-N output projection and all last-token
coordinates. Numerical parity must be replayed before promotion.
"""
import argparse,json
from pathlib import Path
from qwen_build_context_model import body
from qwen_owned_gpu_batch import lower
from qwen_context_payload import prepare,finish
from qwen_inline_stage_compilation import audit_file
from qwen_self_contained_run import digest,timed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('emission','base','output'):p.add_argument(name,type=Path)
    p.add_argument('--rom-views',action='store_true',help='Bind immutable coefficient buffers directly to embedded ROM; executable parity still required')
    p.add_argument('--stream-assembly',action='store_true',help='Retain exact compiler assembly as a bounded lossless compressed stream')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    progress=json.loads((a.emission/'progress.json').read_text());n=progress['positions']
    if progress['status']!='all64-emitted-unvalidated' or len(progress['layers'])!=64 or type(n) is not int or not 1<=n<262144:raise ValueError('Complete fixed-N emission required')
    stages=[];records=[];declarations=None;config=None;old_syncs=0
    for index in range(65):
        folder=a.emission/('final-output' if index==64 else f'layer{index}/compiled')
        decl,math,meta=body(folder,final=index==64)
        if meta['positions']!=n or (index<64 and meta['layerIndex']!=index):raise ValueError('Producer geometry changed')
        if declarations is not None and declarations!=decl:raise ValueError('Framework ABI differs')
        if config is not None and config!=meta['checkpointConfigSha256']:raise ValueError('Checkpoint differs')
        declarations=decl;config=meta['checkpointConfigSha256'];math,lowering=lower(math);old_syncs+=lowering['originalGpuSynchronizations']
        stages.append(f'#[inline(always)]unsafe fn __qwen_compile_stage_{index}(input:&OwnedGpuView,own_payload:usize,batch:&OwnedGpuBatch)->OwnedGpuView{{let output={{'+math+'};output.view()}\n')
        records.append({'stage':index,'sourceSha256':meta['sourceSha256'],'lowering':lowering})
    support=Path(__file__).with_name('qwen_owned_gpu_batch.rs').read_text()
    count=n*5120
    root=f'pub fn predict_vectors(input:&[f32])->Vec<f32>{{assert_eq!(input.len(),{count});unsafe{{let batch=OwnedGpuBatch::new();let uploaded=batch.upload(input);let stage_output=__qwen_compile_stage_0(&uploaded,own_payload,&batch);'
    for index in range(1,65):root+=f'let stage_output=__qwen_compile_stage_{index}(&stage_output,own_payload,&batch);'
    root+='batch.read(&stage_output)}}'
    harness='use std::io::{Read,Write};fn main(){let mut bytes=Vec::new();std::io::stdin().read_to_end(&mut bytes).unwrap();assert_eq!(bytes.len()%('+str(count)+'*4),0);for chunk in bytes.chunks_exact('+str(count)+'*4){let input:Vec<f32>=chunk.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();let start=std::time::Instant::now();let output=predict_vectors(&input);eprintln!("{{\\\"forwardSeconds\\\":{}}}",start.elapsed().as_secs_f64());let raw=unsafe{std::slice::from_raw_parts(output.as_ptr() as *const u8,output.len()*4)};std::io::stdout().write_all(raw).unwrap();}}'
    raw_source=declarations+support+root+harness+''.join(stages)
    raw=a.output/'context-math.rs';raw.write_text(raw_source)
    source,payload_records,size,payload_meta=prepare(raw_source,a.base)
    if payload_meta['checkpointConfigSha256']!=config:raise ValueError('Incompatible executable constants')
    rom_views=None
    if a.rom_views:
        from qwen_no_copy_context_weights import lower as lower_rom_views
        source,rom_views=lower_rom_views(source,payload_records,size)
    rust=a.output/'context.rs';rust.write_text(source);binary=a.output/'context'
    report={'status':'emitted-unvalidated','scope':'Fixed-N all64 closed stages, original numerical kernels, ephemeral GPU producers; executable parity required','sourceIsCompilerIntermediate':True,'wholeModelAdmitted':False,'fullContextDomainAdmitted':False,'positions':n,'decoderLayers':64,'vocabulary':248320,'inputCoordinates':count,'outputCoordinates':248320,'traceBoundaries':False,'finalProjectionVectorCount':n,'originalGpuSynchronizations':old_syncs,'candidateGpuSynchronizations':1,'persistentActivationCache':False,'runtimeGenericLayerLoop':False,'cpuActivationPacking':False,'kernelArithmeticChanged':False,'sourceSha256':digest(rust),'rawSourceSha256':digest(raw),'supportSourceSha256':digest(Path(__file__).with_name('qwen_owned_gpu_batch.rs')),'checkpointConfigSha256':config,'stages':records,'payload':payload_meta}
    if rom_views is not None:
        report.update(rawSourceSha256=None,parentIntermediateSourceSha256=digest(raw),immutableOwnRomGpuViews=rom_views)
    meta_path=a.output/'emission.json';meta_path.write_text(json.dumps(report,indent=2)+'\n')
    command=['rustc','--edition=2021','--cap-lints','allow','-Copt-level=0','-Ccodegen-units=1','--emit=asm,link',str(rust),'-o',str(binary)]
    assembly=rust.with_suffix('.s')
    try:
        if a.stream_assembly:
            from qwen_stream_assembly import compile_stream,discover_intermediate
            intermediate,discovery=discover_intermediate(command,rust,binary,a.output/'assembly-discovery')
            assembly=rust.with_suffix('.s.gz')
            (_,compile_metrics),transport=compile_stream(command,assembly,lambda cmd:timed(cmd,stderr_path=a.output/'compile.log',timeout=1800),intermediate=intermediate)
            report['assemblyTransport']={**transport,'compilerDiscovery':discovery,'path':str(assembly)}
        else:
            _,compile_metrics=timed(command,stderr_path=a.output/'compile.log',timeout=1800)
    except (RuntimeError,MemoryError,TimeoutError) as error:
        report.update(status='compile-failed',compileFailure={'type':type(error).__name__,'message':str(error),'metrics':getattr(error,'metrics',None)})
        meta_path.write_text(json.dumps(report,indent=2)+'\n');raise
    report.update(status='compiled-machine-audit-pending',compile=compile_metrics);meta_path.write_text(json.dumps(report,indent=2)+'\n')
    report['stageElimination']=audit_file(assembly,65,source=source)
    report['ownExecutablePayload']=finish(binary,payload_records,size,a.base)
    report.update(status='compiled-unvalidated',binarySha256=digest(binary),binaryBytes=binary.stat().st_size)
    meta_path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'status':report['status'],'positions':n,'compile':compile_metrics,'binarySha256':report['binarySha256']}))


if __name__=='__main__':main()

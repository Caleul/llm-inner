"""Candidate lowering: fixed mathematical producers, ephemeral GPU intermediates.

No numerical kernel or geometry is changed. This is unvalidated until executable
word comparisons pass against the pinned original-model layer reference.
"""
import argparse,json,re
from pathlib import Path
from qwen_build_context_model import body
from qwen_self_contained_run import digest,timed


def lower(math):
    count=math.count('send0(command,sel("waitUntilCompleted"))')
    if count<1:raise ValueError('Closed GPU producers required')
    original=math
    math=re.sub(r'    let pool=send0\(class\("NSAutoreleasePool"\),sel\("new"\)\);\n','',math)
    math=re.sub(r'    static COMMAND_QUEUE:[^\n]+\n','',math)
    incoming='let incoming=send_bytes(device,sel("newBufferWithBytes:length:options:"),input.as_ptr() as *const c_void,bytes,0);'
    if math.count(incoming)!=count:raise ValueError('Every producer input must have the same closed upload form')
    math=math.replace(incoming,'let incoming=input.buffer;')
    math=math.replace('let command=send0(queue,sel("commandBuffer"));','let command=batch.command;')
    math=math.replace('incoming,0,0','incoming,input.offset,0')
    math=math.replace('send0(encoder,sel("endEncoding"));send0(command,sel("commit"));send0(command,sel("waitUntilCompleted"));','send0(encoder,sel("endEncoding"));')
    math=math.replace('    assert_eq!(send_status(command,sel("status")),4,"Metal command failed");\n','')
    math,outputs=re.subn(r'let output=std::slice::from_raw_parts\(send0\(outgoing,sel\("contents"\)\) as \*const f32,(\d+)\)\.to_vec\(\);',r'let output=batch.own(outgoing,\1);',math)
    if outputs!=count:raise ValueError('Unresolved GPU producer readback')
    math=math.replace('    for value in [incoming,outgoing] {send0(value,sel("release"));}\n','')
    math=math.replace('send0(pool,sel("drain"));output','output')
    math=re.sub(r'Vec::with_capacity\((\d+)\)',r'OwnedGpuPacked::with_capacity(&batch,\1)',math)
    math=re.sub(r'let mut (\w+)=(\w+);(?=\1\.extend_from_slice)',r'let mut \1=OwnedGpuPacked::from_view(&batch,\2);',math)
    math=re.sub(r'(\w+)\[(\d*)\.\.(\d*)\]',lambda m:f'{m[1]}.slice({m[2] or "0"},{m[3] or m[1]+".len()"})',math)
    math=re.sub(r'extend_from_slice\(&([A-Za-z_]\w*)\)',r'extend_from_slice(&\1.view())',math)
    # A terminal immutable alias or fixed last-position slice does not require
    # copying bytes. Do not replace arbitrary host copies elsewhere in the body.
    math=re.sub(r';(final_residual|all_logits\.slice\(\d+,\d+\))\.to_vec\(\)\s*$',r';\1.view()',math)
    if 'waitUntilCompleted' in math or 'input.as_ptr()' in math or 'Vec::' in math or '.to_vec()' in math:raise ValueError('CPU activation computation or readback remains')
    # All scalar reads would be a new CPU numerical producer and are unsupported.
    if re.search(r'\b\w+\[\d+\]',math):raise ValueError('Scalar index must remain in a certified GPU kernel')
    return math,{'originalGpuSynchronizations':count,'candidateGpuSynchronizations':1,'runtimeGenericLayerLoop':False,'persistentActivationCache':False,'kernelArithmeticChanged':False,'cpuActivationPacking':False,'originalMathSha256':__import__('hashlib').sha256(original.encode()).hexdigest()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('layer',type=Path);p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    declarations,math,meta=body(a.layer);math,report=lower(math);n=meta['positions'];count=n*5120
    support=Path(__file__).with_suffix('.rs').read_text()
    source=declarations+support+f'pub fn predict_vectors(input:&[f32])->Vec<f32>{{assert_eq!(input.len(),{count});unsafe{{let batch=OwnedGpuBatch::new();let uploaded=batch.upload(input);let input=&uploaded;let output={{'+math+'};batch.read(&output.view())}}'
    source+='use std::io::{Read,Write};fn main(){let mut bytes=Vec::new();std::io::stdin().read_to_end(&mut bytes).unwrap();assert_eq!(bytes.len()%('+str(count)+'*4),0);for chunk in bytes.chunks_exact('+str(count)+'*4){let input:Vec<f32>=chunk.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();let start=std::time::Instant::now();let output=predict_vectors(&input);eprintln!("{{\\\"forwardSeconds\\\":{}}}",start.elapsed().as_secs_f64());let raw=std::slice::from_raw_parts(output.as_ptr() as *const u8,output.len()*4);std::io::stdout().write_all(raw).unwrap();}}'
    # stdout byte conversion is outside mathematical execution.
    source=source.replace('let raw=std::slice::from_raw_parts(output.as_ptr() as *const u8,output.len()*4);','let raw=unsafe{std::slice::from_raw_parts(output.as_ptr() as *const u8,output.len()*4)};')
    rust=a.output/'context.rs';rust.write_text(source);binary=a.output/'context'
    report.update(status='emitted-unvalidated',positions=n,layerIndex=meta['layerIndex'],sourceSha256=digest(rust),parentSourceSha256=meta['sourceSha256'],checkpointConfigSha256=meta['checkpointConfigSha256'],wholeModelAdmitted=False)
    (a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')
    _,compile_metrics=timed(['rustc','--edition=2021','--cap-lints','allow','-Copt-level=0',str(rust),'-o',str(binary)],stderr_path=a.output/'compile.log',timeout=900)
    report.update(status='compiled-unvalidated',compile=compile_metrics,binarySha256=digest(binary),binaryBytes=binary.stat().st_size)
    (a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()

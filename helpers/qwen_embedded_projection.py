"""Build-time emission of one fixed projection inside its owning function.

Coefficient data and compiled code are incorporated in the same function's
binary. No activation computation or model helper is called at runtime.
"""
import hashlib
import json
from pathlib import Path
from qwen_compiled_metal_exp import source


def emit(reader,tensor,archive,output,width,rows,*,cache_constants=False,coefficient_sources=None):
    prefix=tensor.removesuffix('.weight')
    template=source(archive).replace('v_Expfloat32float32','qwen_fixed_qmv')
    declarations=template[:template.index('unsafe fn evaluate')].replace('use std::io::{Read,Write};','')
    declarations=declarations.replace('unsafe fn ', '#[inline(always)]\nunsafe fn ')
    gpu=template[template.index('    let pool='):template.index('\nfn main()')]
    gpu=gpu[:gpu.rfind('}')]
    gpu=gpu.replace('    assert!(input.len()<=u32::MAX as usize);let count=input.len() as u32;','')
    gpu=gpu.replace('let outgoing=send_length(device,sel("newBufferWithLength:options:"),bytes,0);',f'let outgoing=send_length(device,sel("newBufferWithLength:options:"),{rows}*4,0);')
    coefficients={};coefficient_declarations=[]
    for index,suffix in enumerate(('weight','scales','biases'),1):
        data,start,info=reader.tensors[prefix+'.'+suffix]
        if info['shape']!=[rows,width//(8 if index==1 else 64)] or info['dtype']!=('U32' if index==1 else 'BF16'):
            raise ValueError('Checkpoint Q4 matrix geometry/dtype mismatch')
        length=info['data_offsets'][1]-info['data_offsets'][0]
        expected_sha=hashlib.sha256(memoryview(data)[start:start+length]).hexdigest()
        if coefficient_sources is None:
            path=Path(output)/(suffix+'.bin');path.write_bytes(data[start:start+length])
        else:
            if expected_sha not in coefficient_sources:raise ValueError('Missing certified reusable coefficient leaf')
            path=Path(coefficient_sources[expected_sha]);checksum=hashlib.sha256()
            with path.open('rb') as stream:
                while block:=stream.read(1024*1024):checksum.update(block)
            if path.stat().st_size!=length or checksum.hexdigest()!=expected_sha:raise ValueError('Reusable coefficient leaf differs from checkpoint')
        coefficients[suffix]={'bytes':length,'sha256':expected_sha} 
        name=f'coeff{index}'
        declaration=f'let {name}_bytes=include_bytes!({json.dumps(str(path.resolve()))});let {name}=send_bytes(device,sel("newBufferWithBytes:length:options:"),{name}_bytes.as_ptr() as *const c_void,{name}_bytes.len(),0);assert!(!{name}.is_null());\n'
        coefficient_declarations.append(declaration)
        gpu=gpu.replace('    let command=',declaration+'    let command=',1)
    gpu=gpu.replace('outgoing,0,1','outgoing,0,4')
    begin=gpu.index('    send_set_bytes(encoder');end=gpu.index('    send_dispatch(encoder',begin)
    bindings=''.join(f'send_buffer(encoder,sel("setBuffer:offset:atIndex:"),coeff{i},0,{i});' for i in range(1,4))
    gpu=gpu[:begin]+bindings+'\n'+gpu[end:]
    gpu=gpu.replace('width:input.len()',f'width:{rows}*32').replace('width:256','width:32')
    gpu=gpu.replace('as *const f32,input.len()',f'as *const f32,{rows}')
    gpu=gpu.replace('[incoming,outgoing,queue','[coeff1,coeff2,coeff3,incoming,outgoing,queue')
    if cache_constants:
        for declaration in coefficient_declarations:gpu=gpu.replace(declaration,'',1)
        begin=gpu.index('    let device=');end=gpu.index('    let queue=',begin)
        initialization=gpu[begin:end]+''.join(coefficient_declarations)
        cached='    static CONSTANTS:std::sync::OnceLock<(usize,usize,usize,usize,usize,usize)>=std::sync::OnceLock::new();\n'
        cached+='    let handles=CONSTANTS.get_or_init(||unsafe{'+initialization
        cached+='send0(function,sel("release"));(device as usize,pipeline as usize,library as usize,coeff1 as usize,coeff2 as usize,coeff3 as usize)});\n'
        cached+='    let device=handles.0 as Id;let pipeline=handles.1 as Id;let coeff1=handles.3 as Id;let coeff2=handles.4 as Id;let coeff3=handles.5 as Id;\n'
        gpu=gpu[:begin]+cached+gpu[end:]
        gpu=gpu.replace('[coeff1,coeff2,coeff3,incoming,outgoing,queue,pipeline,function,library,device]','[incoming,outgoing,queue]')
    report={'tensor':tensor,'width':width,'rows':rows,'coefficients':coefficients,
        'compiledArchiveSha256':hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
        'runtimeShaderCompilation':False,'checkpointReadAtRuntime':False,'immutableConstantsCached':cache_constants,'persistentActivationCache':False,'wholeModelAdmitted':False,'compileTimeCoefficientReuse':coefficient_sources is not None}
    return declarations,gpu,report

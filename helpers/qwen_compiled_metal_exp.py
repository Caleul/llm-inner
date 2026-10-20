"""Emit a standalone exp primitive with a compiled Metal library embedded.

This validates a numerical backend primitive, not complete model admission.
It loads no shader source, checkpoint, Python or external library file at runtime.
Apple system framework calls provide device execution.
"""
import argparse
import hashlib
import json
from pathlib import Path


def source(library,primitive='exp',*,cache_pipeline=False):
    kernels={'exp':'v_Expfloat32float32','sigmoid':'v_Sigmoidfloat32float32'}
    if primitive not in kernels:raise ValueError('Uncertified compiled primitive')
    template=Path(__file__).with_name('qwen_metal_exp_bridge.rs').read_text()
    template=template.replace('//! Standalone numerical Metal bridge diagnostic, not a complete model.','//! Embedded compiled Metal exp primitive, not a complete model.')
    template=template.replace('    fn objc_getClass', '    fn dispatch_data_create(data:*const c_void,size:usize,queue:Id,destructor:Id)->Id;\n    fn dispatch_release(object:Id);\n    fn objc_getClass')
    template=template.replace('    #[link_name="objc_msgSend"] fn send_library', '    #[link_name="objc_msgSend"] fn send_library_bytes(receiver:Id,selector:Id,data:Id,error:*mut Id)->Id;\n    #[link_name="objc_msgSend"] fn send_set_bytes(receiver:Id,selector:Id,data:*const c_void,length:usize,index:usize);\n    #[link_name="objc_msgSend"] fn send_library')
    start=template.index('const SOURCE:&str=');end=template.index('unsafe fn evaluate',start)
    template=template[:start]+template[end:]
    start=template.index('    let options=');end=template.index('    let pipeline=',start)
    replacement='''    let library_bytes=include_bytes!(LIBRARY_PATH);
    let encoded=dispatch_data_create(library_bytes.as_ptr() as *const c_void,library_bytes.len(),std::ptr::null_mut(),std::ptr::null_mut());
    let mut error=std::ptr::null_mut();
    let library=send_library_bytes(device,sel("newLibraryWithData:error:"),encoded,&mut error);
    dispatch_release(encoded);
    assert!(!library.is_null(),"Compiled library: {}",error_text(error));
    let function=send1(library,sel("newFunctionWithName:"),string("v_Expfloat32float32"));assert!(!function.is_null());
'''.replace('LIBRARY_PATH',json.dumps(str(Path(library).resolve())))
    template=template[:start]+replacement+template[end:]
    template=template.replace('    let bytes=input.len()*4;', '    assert!(input.len()<=u32::MAX as usize);let count=input.len() as u32;\n    let bytes=input.len()*4;')
    template=template.replace('    send_dispatch(encoder', '    send_set_bytes(encoder,sel("setBytes:length:atIndex:"),&count as *const u32 as *const c_void,4,2);\n    send_dispatch(encoder')
    template=template.replace('library,options,device','library,device')
    if cache_pipeline:
        start=template.index('    let device=MTLCreateSystemDefaultDevice();')
        end=template.index('    let queue=',start)
        initialization=template[start:end]
        # Owned immutable system objects only. No input, output or activation
        # buffer survives the call. The static belongs to this function.
        cached='    static PIPELINE:std::sync::OnceLock<(usize,usize,usize)>=std::sync::OnceLock::new();\n'
        cached+='    let handles=PIPELINE.get_or_init(||unsafe{'+initialization
        cached+='send0(function,sel("release"));(device as usize,pipeline as usize,library as usize)});\n'
        cached+='    let device=handles.0 as Id;let pipeline=handles.1 as Id;\n'
        template=template[:start]+cached+template[end:]
        template=template.replace('[incoming,outgoing,queue,pipeline,function,library,device]','[incoming,outgoing,queue]')
    return template.replace('v_Expfloat32float32',kernels[primitive])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('library',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    args.output.joinpath('exp.rs').write_text(source(args.library))
    report={'scope':'Embedded compiled Metal exp primitive, not complete model','wholeModelAdmitted':False,
        'librarySha256':hashlib.sha256(args.library.read_bytes()).hexdigest(),'libraryBytes':args.library.stat().st_size,
        'shaderSourceCompiledAtRuntime':False,'externalLibraryFileReadAtRuntime':False,'function':'v_Expfloat32float32'}
    (args.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

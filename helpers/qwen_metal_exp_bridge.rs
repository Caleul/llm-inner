//! Standalone numerical Metal bridge diagnostic, not a complete model.
#![allow(clashing_extern_declarations)]
use std::ffi::{c_char,c_void,CStr,CString};
use std::io::{Read,Write};
type Id=*mut c_void;
#[repr(C)]
#[derive(Clone,Copy)]
struct Size {width:usize,height:usize,depth:usize}
#[link(name="Metal",kind="framework")]
extern "C" {fn MTLCreateSystemDefaultDevice()->Id;}
#[link(name="Foundation",kind="framework")]
extern "C" {}
#[link(name="objc")]
extern "C" {
    fn objc_getClass(name:*const c_char)->Id;
    fn sel_registerName(name:*const c_char)->Id;
    #[link_name="objc_msgSend"] fn send0(receiver:Id,selector:Id)->Id;
    #[link_name="objc_msgSend"] fn send1(receiver:Id,selector:Id,value:Id)->Id;
    #[link_name="objc_msgSend"] fn send_bool(receiver:Id,selector:Id,value:bool);
    #[link_name="objc_msgSend"] fn send_library(receiver:Id,selector:Id,source:Id,options:Id,error:*mut Id)->Id;
    #[link_name="objc_msgSend"] fn send_pipeline(receiver:Id,selector:Id,function:Id,error:*mut Id)->Id;
    #[link_name="objc_msgSend"] fn send_bytes(receiver:Id,selector:Id,bytes:*const c_void,length:usize,options:usize)->Id;
    #[link_name="objc_msgSend"] fn send_length(receiver:Id,selector:Id,length:usize,options:usize)->Id;
    #[link_name="objc_msgSend"] fn send_buffer(receiver:Id,selector:Id,buffer:Id,offset:usize,index:usize);
    #[link_name="objc_msgSend"] fn send_dispatch(receiver:Id,selector:Id,grid:Size,group:Size);
    #[link_name="objc_msgSend"] fn send_status(receiver:Id,selector:Id)->usize;
}
unsafe fn sel(name:&str)->Id {sel_registerName(CString::new(name).unwrap().as_ptr())}
unsafe fn class(name:&str)->Id {objc_getClass(CString::new(name).unwrap().as_ptr())}
unsafe fn string(value:&str)->Id {let text=CString::new(value).unwrap();send1(class("NSString"),sel("stringWithUTF8String:"),text.as_ptr() as Id)}
unsafe fn error_text(error:Id)->String {
    if error.is_null(){return "no error detail".into();}
    let description=send0(error,sel("localizedDescription"));
    let text=send0(description,sel("UTF8String"));
    CStr::from_ptr(text as *const c_char).to_string_lossy().into_owned()
}
const SOURCE:&str=r#"#include <metal_stdlib>
using namespace metal;
kernel void qwen_exp(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint index [[thread_position_in_grid]]) {
    output[index]=metal::precise::exp(input[index]);
}"#;
unsafe fn evaluate(input:&[f32])->Vec<f32> {
    if input.is_empty(){return Vec::new();}
    let pool=send0(class("NSAutoreleasePool"),sel("new"));
    let device=MTLCreateSystemDefaultDevice();assert!(!device.is_null(),"Metal device unavailable");
    let options=send0(class("MTLCompileOptions"),sel("new"));
    send_bool(options,sel("setFastMathEnabled:"),false);
    let mut error=std::ptr::null_mut();
    let library=send_library(device,sel("newLibraryWithSource:options:error:"),string(SOURCE),options,&mut error);
    assert!(!library.is_null(),"Metal compilation: {}",error_text(error));
    let function=send1(library,sel("newFunctionWithName:"),string("qwen_exp"));assert!(!function.is_null());
    let pipeline=send_pipeline(device,sel("newComputePipelineStateWithFunction:error:"),function,&mut error);
    assert!(!pipeline.is_null(),"Metal pipeline: {}",error_text(error));
    let queue=send0(device,sel("newCommandQueue"));
    let bytes=input.len()*4;
    let incoming=send_bytes(device,sel("newBufferWithBytes:length:options:"),input.as_ptr() as *const c_void,bytes,0);
    let outgoing=send_length(device,sel("newBufferWithLength:options:"),bytes,0);
    assert!(!incoming.is_null()&&!outgoing.is_null());
    let command=send0(queue,sel("commandBuffer"));
    let encoder=send0(command,sel("computeCommandEncoder"));
    send1(encoder,sel("setComputePipelineState:"),pipeline);
    send_buffer(encoder,sel("setBuffer:offset:atIndex:"),incoming,0,0);
    send_buffer(encoder,sel("setBuffer:offset:atIndex:"),outgoing,0,1);
    send_dispatch(encoder,sel("dispatchThreads:threadsPerThreadgroup:"),Size{width:input.len(),height:1,depth:1},Size{width:256,height:1,depth:1});
    send0(encoder,sel("endEncoding"));send0(command,sel("commit"));send0(command,sel("waitUntilCompleted"));
    assert_eq!(send_status(command,sel("status")),4,"Metal command failed");
    let output=std::slice::from_raw_parts(send0(outgoing,sel("contents")) as *const f32,input.len()).to_vec();
    for value in [incoming,outgoing,queue,pipeline,function,library,options,device] {send0(value,sel("release"));}
    send0(pool,sel("drain"));output
}
fn main(){
    let mut bytes=Vec::new();std::io::stdin().read_to_end(&mut bytes).unwrap();assert_eq!(bytes.len()%4,0);
    let input:Vec<f32>=bytes.chunks_exact(4).map(|value|f32::from_le_bytes(value.try_into().unwrap())).collect();
    let output=unsafe{evaluate(&input)};
    let mut words=Vec::with_capacity(output.len()*4);for value in output{words.extend_from_slice(&value.to_le_bytes());}
    std::io::stdout().write_all(&words).unwrap();
}

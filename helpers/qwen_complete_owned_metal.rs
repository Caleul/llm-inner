// Framework transport for already compiled, embedding-only scalar entries.
// Buffers belong to this call; no activation survives it.
#![allow(clashing_extern_declarations,non_snake_case)]
use std::ffi::{c_char,c_void,CStr,CString};
type Id=*mut c_void;
#[repr(C)]#[derive(Clone,Copy)]struct Size{width:usize,height:usize,depth:usize}
#[link(name="Metal",kind="framework")]extern "C"{fn MTLCreateSystemDefaultDevice()->Id;}
#[link(name="Foundation",kind="framework")]extern "C"{}
#[link(name="objc")]extern "C"{
 fn objc_getClass(name:*const c_char)->Id;
 fn sel_registerName(name:*const c_char)->Id;
 fn dispatch_data_create(data:*const c_void,size:usize,queue:Id,destructor:Id)->Id;
 fn dispatch_release(object:Id);
 #[link_name="objc_msgSend"]fn send0(receiver:Id,selector:Id)->Id;
 #[link_name="objc_msgSend"]fn send1(receiver:Id,selector:Id,value:Id)->Id;
 #[link_name="objc_msgSend"]fn send_library(receiver:Id,selector:Id,data:Id,error:*mut Id)->Id;
 #[link_name="objc_msgSend"]fn send_pipeline(receiver:Id,selector:Id,function:Id,error:*mut Id)->Id;
 #[link_name="objc_msgSend"]fn send_bytes(receiver:Id,selector:Id,bytes:*const c_void,length:usize,options:usize)->Id;
 #[link_name="objc_msgSend"]fn send_length(receiver:Id,selector:Id,length:usize,options:usize)->Id;
 #[link_name="objc_msgSend"]fn send_buffer(receiver:Id,selector:Id,buffer:Id,offset:usize,index:usize);
 #[link_name="objc_msgSend"]fn send_dispatch(receiver:Id,selector:Id,grid:Size,group:Size);
 #[link_name="objc_msgSend"]fn send_status(receiver:Id,selector:Id)->usize;
}
unsafe fn sel(name:&str)->Id{sel_registerName(CString::new(name).unwrap().as_ptr())}
unsafe fn class(name:&str)->Id{objc_getClass(CString::new(name).unwrap().as_ptr())}
unsafe fn string(value:&str)->Id{let s=CString::new(value).unwrap();send1(class("NSString"),sel("stringWithUTF8String:"),s.as_ptr() as Id)}
unsafe fn error_text(error:Id)->String{if error.is_null(){return "no detail".into();}let text=send0(send0(error,sel("localizedDescription")),sel("UTF8String"));CStr::from_ptr(text as *const c_char).to_string_lossy().into_owned()}
struct Owned(Id);impl Drop for Owned{fn drop(&mut self){unsafe{if !self.0.is_null(){send0(self.0,sel("release"));}}}}
struct Pool(Id);impl Drop for Pool{fn drop(&mut self){unsafe{send0(self.0,sel("drain"));}}}
struct DispatchData(Id);impl Drop for DispatchData{fn drop(&mut self){unsafe{dispatch_release(self.0);}}}
fn evaluate_owned(input:&[f32],library_bytes:&'static [u8],kernel:&str,output_count:usize)->Vec<f32>{evaluate_owned_with_constants(input,library_bytes,kernel,output_count,&[])}
fn evaluate_owned_with_constants(input:&[f32],library_bytes:&'static [u8],kernel:&str,output_count:usize,constants:&'static [u8])->Vec<f32>{evaluate_owned_group_with_constants(input,library_bytes,kernel,output_count,constants,32)}
fn evaluate_owned_group_with_constants(input:&[f32],library_bytes:&'static [u8],kernel:&str,output_count:usize,constants:&'static [u8],threads:usize)->Vec<f32>{unsafe{
 assert!(threads>=32&&threads<=1024&&threads%32==0,"Compiled complete SIMD launch required");
 let _pool=Pool(send0(class("NSAutoreleasePool"),sel("new")));
 let device=Owned(MTLCreateSystemDefaultDevice());assert!(!device.0.is_null(),"Metal device unavailable");
 let data=DispatchData(dispatch_data_create(library_bytes.as_ptr() as *const c_void,library_bytes.len(),std::ptr::null_mut(),std::ptr::null_mut()));
 assert!(!data.0.is_null(),"Compiled library data unavailable");
 let mut error=std::ptr::null_mut();
 let library=Owned(send_library(device.0,sel("newLibraryWithData:error:"),data.0,&mut error));
 assert!(!library.0.is_null(),"Compiled library: {}",error_text(error));
 let function=Owned(send1(library.0,sel("newFunctionWithName:"),string(kernel)));assert!(!function.0.is_null(),"Compiled function missing: {}",kernel);
 let pipeline=Owned(send_pipeline(device.0,sel("newComputePipelineStateWithFunction:error:"),function.0,&mut error));
 assert!(!pipeline.0.is_null(),"Compiled pipeline: {}",error_text(error));
 assert_eq!(send_status(pipeline.0,sel("threadExecutionWidth")),32,"Specialized calculation requires SIMD32");
 assert!(send_status(pipeline.0,sel("maxTotalThreadsPerThreadgroup"))>=threads,"Incomplete SIMD launch unavailable");
 let queue=Owned(send0(device.0,sel("newCommandQueue")));assert!(!queue.0.is_null());
 let input_bytes=input.len().checked_mul(4).unwrap();let output_bytes=output_count.checked_mul(4).unwrap();
 let incoming=Owned(send_bytes(device.0,sel("newBufferWithBytes:length:options:"),input.as_ptr() as *const c_void,input_bytes,0));
 let outgoing=Owned(send_length(device.0,sel("newBufferWithLength:options:"),output_bytes,0));
 assert!(!incoming.0.is_null()&&!outgoing.0.is_null(),"Embedding/output allocation failed");
 let compiled_constants=Owned(if constants.is_empty(){std::ptr::null_mut()}else{assert_eq!(constants.len()%4,0);let buffer=send_bytes(device.0,sel("newBufferWithBytes:length:options:"),constants.as_ptr() as *const c_void,constants.len(),0);assert!(!buffer.is_null(),"Compiled constant allocation failed");buffer});
 let command=send0(queue.0,sel("commandBuffer"));assert!(!command.is_null());
 let encoder=send0(command,sel("computeCommandEncoder"));assert!(!encoder.is_null());
 send1(encoder,sel("setComputePipelineState:"),pipeline.0);
 send_buffer(encoder,sel("setBuffer:offset:atIndex:"),incoming.0,0,0);
 send_buffer(encoder,sel("setBuffer:offset:atIndex:"),outgoing.0,0,1);
 if !compiled_constants.0.is_null(){send_buffer(encoder,sel("setBuffer:offset:atIndex:"),compiled_constants.0,0,2);}
 let simd=Size{width:threads,height:1,depth:1};send_dispatch(encoder,sel("dispatchThreads:threadsPerThreadgroup:"),simd,simd);
 send0(encoder,sel("endEncoding"));send0(command,sel("commit"));send0(command,sel("waitUntilCompleted"));
 assert_eq!(send_status(command,sel("status")),4,"Specialized Metal execution failed");
 std::slice::from_raw_parts(send0(outgoing.0,sel("contents")) as *const f32,output_count).to_vec()
}}

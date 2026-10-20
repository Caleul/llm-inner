//! Build-time inventory of a compiled Metal library; no model admission.
use std::ffi::{c_char,c_void,CStr,CString};
type Id=*mut c_void;
#[link(name="Metal",kind="framework")] extern "C" {fn MTLCreateSystemDefaultDevice()->Id;}
#[link(name="Foundation",kind="framework")] extern "C" {}
#[link(name="objc")] extern "C" {
fn objc_getClass(name:*const c_char)->Id;
fn sel_registerName(name:*const c_char)->Id;
#[link_name="objc_msgSend"] fn send0(object:Id,selector:Id)->Id;
#[link_name="objc_msgSend"] fn send1(object:Id,selector:Id,arg:Id)->Id;
#[link_name="objc_msgSend"] fn pipeline(object:Id,selector:Id,function:Id,options:usize,reflection:*mut Id,error:*mut Id)->Id;
#[link_name="objc_msgSend"] fn library(object:Id,selector:Id,url:Id,error:*mut Id)->Id;
}
unsafe fn selector(value:&str)->Id{sel_registerName(CString::new(value).unwrap().as_ptr())}
unsafe fn class(value:&str)->Id{objc_getClass(CString::new(value).unwrap().as_ptr())}
unsafe fn string(value:&str)->Id{send1(class("NSString"),selector("stringWithUTF8String:"),CString::new(value).unwrap().as_ptr() as Id)}
fn main(){unsafe{
let path=std::env::args().nth(1).expect("Compiled metallib path required");
let pool=send0(class("NSAutoreleasePool"),selector("new"));
let device=MTLCreateSystemDefaultDevice();assert!(!device.is_null());
let url=send1(class("NSURL"),selector("fileURLWithPath:"),string(&path));
let mut error=std::ptr::null_mut();let lib=library(device,selector("newLibraryWithURL:error:"),url,&mut error);
if lib.is_null(){let detail=send0(error,selector("localizedDescription"));let text=send0(detail,selector("UTF8String"));panic!("{}",CStr::from_ptr(text as *const c_char).to_string_lossy());}
if let Some(name)=std::env::args().nth(2){
let function=send1(lib,selector("newFunctionWithName:"),string(&name));assert!(!function.is_null(),"Missing function");
let mut reflection=std::ptr::null_mut();let state=pipeline(device,selector("newComputePipelineStateWithFunction:options:reflection:error:"),function,3,&mut reflection,&mut error);assert!(!state.is_null(),"Pipeline creation failed");
let arguments=send0(reflection,selector("arguments"));let count=send0(arguments,selector("count")) as usize;
println!("{{\"function\":\"{}\",\"arguments\":[",name);
for index in 0..count{let arg=send1(arguments,selector("objectAtIndex:"),index as Id);let text=send0(send0(arg,selector("name")),selector("UTF8String"));let name=CStr::from_ptr(text as *const c_char).to_string_lossy();let kind=send0(arg,selector("type")) as usize;let binding=send0(arg,selector("index")) as usize;let size=if kind==0 {send0(arg,selector("bufferDataSize")) as usize}else{0};println!("{}{{\"name\":\"{}\",\"type\":{},\"index\":{},\"size\":{}}}",if index==0{""}else{","},name,kind,binding,size);}
println!("]}}");send0(state,selector("release"));send0(function,selector("release"));send0(lib,selector("release"));send0(device,selector("release"));send0(pool,selector("drain"));return;
}
let names=send0(lib,selector("functionNames"));let count=send0(names,selector("count")) as usize;
for index in 0..count{let name=send1(names,selector("objectAtIndex:"),index as Id);let text=send0(name,selector("UTF8String"));println!("{}",CStr::from_ptr(text as *const c_char).to_string_lossy());}
send0(lib,selector("release"));send0(device,selector("release"));send0(pool,selector("drain"));
}}

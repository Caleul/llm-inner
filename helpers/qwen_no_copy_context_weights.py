"""Candidate immutable Metal views of page-aligned own-executable coefficients.

Every GPU view remains inside the embedded payload, including alignment padding.
The original coefficient bytes and shader arithmetic are unchanged. The mmap
belongs to the executable and outlives all immutable Metal views. No fallback
allocation is hidden: unsupported mappings fail the candidate explicitly.
"""
import re


def lower(source,records,payload_size):
    page=16384;by_offset={r['payloadOffset']:r for r in records};count=0
    pattern=re.compile(r'let (coeff[123]_bytes)=\(own_payload\+(\d+)\) as \*const u8;let (coeff[123])=send_bytes\(device,sel\("newBufferWithBytes:length:options:"\),\1 as \*const c_void,(\d+),0\);')
    def replace(m):
        nonlocal count
        offset=int(m[2]);size=int(m[4]);record=by_offset.get(offset);rounded=(size+page-1)//page*page
        if record is None or record['bytes']!=size or offset%page or offset+rounded>payload_size:raise ValueError('Exact page-aligned own coefficient range required')
        next_offset=min((v for v in by_offset if v>offset),default=payload_size)
        if offset+rounded>next_offset:raise ValueError('A coefficient GPU view must not consume another coefficient')
        count+=1
        return f'let {m[1]}=(own_payload+{offset}) as *const u8;let {m[3]}=send_own_nocopy(device,sel("newBufferWithBytesNoCopy:length:options:deallocator:"),{m[1]} as *const c_void,{rounded},0,std::ptr::null_mut());'
    result=pattern.sub(replace,source)
    if count<1 or re.search(r'let coeff[123]=send_bytes\(',result):raise ValueError('Every own coefficient occurrence must use the certified page view')
    declaration='extern "C"{#[link_name="objc_msgSend"]fn send_own_nocopy(receiver:Id,selector:Id,bytes:*const c_void,length:usize,options:usize,deallocator:Id)->Id;}\n'
    # This declaration does not add mathematical execution or mutable inputs.
    marker='type Id=*mut c_void;'
    if result.count(marker)!=1:raise ValueError('One fixed Metal ABI required')
    result=result.replace(marker,marker+'\n'+declaration)
    return result,{'coefficientOccurrences':count,'pageBytes':page,'ownPayloadReadOnlyViews':True,'coefficientCpuToGpuCopies':0,'runtimeExternalWeightFile':False,'kernelArithmeticChanged':False,'persistentActivationCache':False,'unsupportedMappingBehavior':'Explicit buffer creation failure; no silent copy fallback','numericalParityRequired':True}

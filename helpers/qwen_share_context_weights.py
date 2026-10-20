"""Share only immutable incorporated weight buffers between fixed-N calculations."""
import re


def share(text,records):
    positions={int(item['payloadOffset']):(index,int(item['bytes'])) for index,item in enumerate(records)}
    if len(positions)!=len(records):raise ValueError('Distinct immutable payload ranges required')
    pattern=re.compile(r'let (coeff[123]_bytes)=\(own_payload\+(\d+)\) as \*const u8;let (coeff[123])=send_bytes\(device,sel\("newBufferWithBytes:length:options:"\),\1 as \*const c_void,(\d+),0\);')
    counts={};actual=[]
    def replace(match):
        pointer,offset,value,size=match.groups();offset=int(offset);size=int(size)
        if offset not in positions or positions[offset][1]!=size:raise ValueError('Weight initialization does not match incorporated immutable leaf')
        index=positions[offset][0];counts[index]=counts.get(index,0)+1;actual.append({'index':index,'payloadOffset':offset,'bytes':size})
        return f'let {pointer}=(own_payload+{offset}) as *const u8;let {value}=*crate::OWN_WEIGHT_BUFFERS[{index}].get_or_init(||unsafe{{send_bytes(device,sel("newBufferWithBytes:length:options:"),{pointer} as *const c_void,{size},0) as usize}}) as Id;'
    output,count=pattern.subn(replace,text)
    if not count or re.search(r'let coeff[123]=send_bytes\(device,sel\("newBufferWithBytes:length:options:"\),coeff[123]_bytes',output):raise ValueError('Complete immutable weight sharing required')
    return output,{'scope':'Immutable coefficient buffers only; activations never shared across calls or contexts','coefficientOccurrences':count,'uniqueImmutableLeaves':len(counts),'bufferSlots':len(records),'bindings':actual,'persistentActivationCache':False,'externalModelRead':False}


def declaration(count):
    if type(count) is not int or count<1:raise ValueError('Complete weight leaf count required')
    return f'static OWN_WEIGHT_BUFFERS:[std::sync::OnceLock<usize>;{count}]=[const{{std::sync::OnceLock::new()}};{count}];\n'

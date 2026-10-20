"""Incorporate verified context coefficients in the owning executable payload."""
import json,re
from pathlib import Path
from qwen_executable_payload import layout,incorporate,reuse_payload
from qwen_self_contained_run import digest


def prepare(text,base):
    base=Path(base);m=json.loads((base.parent/'emission.json').read_text());records,size=layout(m['nativeConstants']);by_hash={v['sourceSha256']:v for v in records};count=0
    pattern=re.compile(r'let (coeff[123]_bytes)=include_bytes!\(("(?:[^"\\]|\\.)*")\);let (coeff[123])=send_bytes\(device,sel\("newBufferWithBytes:length:options:"\),\1\.as_ptr\(\) as \*const c_void,\1\.len\(\),0\);')
    def replace(match):
        nonlocal count
        path=Path(json.loads(match[2]));sha=digest(path)
        if sha not in by_hash or path.stat().st_size!=by_hash[sha]['bytes']:raise ValueError('Context coefficient has no verified own-payload producer')
        item=by_hash[sha];ptr=item['pointerSymbol'];count+=1
        return f'let {match[1]}:*const u8;std::arch::asm!("adrp {{ptr}},_{ptr}@PAGE","ldr {{ptr}},[{{ptr}},_{ptr}@PAGEOFF]",ptr=out(reg) {match[1]},options(nostack,readonly,preserves_flags));let {match[3]}=send_bytes(device,sel("newBufferWithBytes:length:options:"),{match[1]} as *const c_void,{item["bytes"]},0);'
    text=pattern.sub(replace,text)
    if not count or re.search(r'let coeff[123]_bytes=include_bytes!',text):raise ValueError('Complete fixed coefficient mapping required')
    text,actual=incorporate(text,records,size,entry_function='predict_vectors',input_dtype='f32')
    if actual!=count:raise ValueError('Unresolved context coefficient addresses')
    return text,records,size,{'coefficientOccurrences':count,'payloadBytes':size,'checkpointConfigSha256':m['checkpointConfigSha256'],'runtimeBaseExecutableRequired':False,'persistentActivationCache':False}


def finish(binary,records,size,base):
    return reuse_payload(binary,records,size,base,sparse_padding=True)

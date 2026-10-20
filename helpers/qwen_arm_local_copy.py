"""Incorporated unrolled typed local-vector copies, no mathematical helpers."""
import json
from pathlib import Path
from qwen_arm_code_blob import assemble


def emit(output,segments,result,*,dtype='F32'):
    segments=tuple(segments)
    if dtype not in ('F32','F64') or not segments or len(segments)>64:raise ValueError('Complete bounded typed local segments required')
    for name,source_dtype,start,count in segments:
        if source_dtype not in ('F32','F64') or not isinstance(start,int) or not isinstance(count,int) or start<0 or count<1:raise ValueError('Complete typed local segment required')
    sources={}
    for name,source_dtype,start,count in segments:
        if name in sources and sources[name][0]!=source_dtype:raise ValueError('Incompatible producer dtype')
        sources[name]=(source_dtype,max(sources.get(name,(source_dtype,0))[1],start+count))
    if len(sources)>3:raise ValueError('Up to three complete source producers required')
    output=Path(output);output.mkdir(parents=True,exist_ok=True);width=sum(s[3] for s in segments);bindings=[];lines=['.text','mrs x23, fpcr','msr fpcr, xzr'];registers=('x21','x20','x25');operands=[];source_registers={}
    for register,(name,(source_dtype,end)) in zip(registers,sources.items()):
        local=f'copy_source{len(bindings)}';bindings.append(f'let {local}:&[{source_dtype.lower()}]=&{name}[..];assert!({local}.len()>={end});\n');operands.append(f'in("{register}") {local}.as_ptr()');source_registers[name]=register
    for name,source_dtype,start,count in segments:
        offset=start*(4 if source_dtype=='F32' else 8)
        if offset>=2**64:raise ValueError('Local offset exceeds native address width')
        lines.append('mov x13, '+source_registers[name])
        if offset:
            lines.append(f'movz x14, #{offset&65535}')
            for shift in (16,32,48):
                if (offset>>shift)&65535:lines.append(f'movk x14, #{(offset>>shift)&65535}, lsl #{shift}')
            lines.append('add x13, x13, x14')
        for i in range(count):
            lines.append(f'ldr {"s0" if source_dtype=="F32" else "d0"}, [x13], #{4 if source_dtype=="F32" else 8}')
            if source_dtype!=dtype:lines.append('fcvt '+('s0, d0' if dtype=='F32' else 'd0, s0'))
            lines.append(f'str {"s0" if dtype=="F32" else "d0"}, [x22], #{4 if dtype=="F32" else 8}')
    lines.append('msr fpcr, x23');source=output/'copy.asm';source.write_text('\n'.join(lines)+'\n');blob,report=assemble(source)
    body=''.join(bindings)+f'let mut {result}=vec![0.0{dtype.lower()};{width}];unsafe{{std::arch::asm!('+json.dumps('.incbin "'+str(blob.resolve())+'"')+','+','.join(operands)+f',inout("x22") {result}.as_mut_ptr()=>_,lateout("x23") _,clobber_abi("C"),options(nostack));}}\n'
    report.update(width=width,segments=[{'source':s[0],'dtype':s[1],'start':s[2],'count':s[3]} for s in segments],outputDtype=dtype,persistentActivationCache=False);return body,report

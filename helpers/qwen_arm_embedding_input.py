"""Incorporated BF16 input conversion without expanding thousands of Rust ifs."""
import json
from pathlib import Path
from qwen_arm_code_blob import assemble


def emit(output,width=5120,*,heap=False):
    if not isinstance(width,int) or width<1:raise ValueError('Complete positive embedding width required')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    lines=['.text','mrs x23, fpcr','msr fpcr, xzr','mov w10, #0x7fff','mov w11, #0xffff0000','mov w14, #0x7f800000']
    for i in range(width):
        lines+=['ldr d0, [x21], #8','fcvt s0, d0','fmov w9, s0','and w13, w9, #0x7fffffff','cmp w13, w14',f'b.ls Lround{i}','and w9, w9, w11','orr w9, w9, #0x00400000',f'b Lstore{i}',f'Lround{i}:','ubfx w12, w9, #16, #1','add w9, w9, w10','add w9, w9, w12','and w9, w9, w11',f'Lstore{i}:','fmov s0, w9','fcvt d0, s0','str d0, [x22], #8']
    lines+=['msr fpcr, x23'];source=output/'entry.asm';source.write_text('\n'.join(lines)+'\n');blob,report=assemble(source)
    storage=f'vec![0.0f64;{width}]' if heap else f'[0.0f64;{width}]'
    body=f'let mut converted={storage};unsafe{{std::arch::asm!('+json.dumps('.incbin "'+str(blob.resolve())+'"')+',inout("x21") input.as_ptr()=>_,inout("x22") converted.as_mut_ptr()=>_,lateout("x23") _,clobber_abi("C"),options(nostack));}let input=&converted[..];\n'
    report.update(width=width,dtype='BF16 expanded to F64',rounding='nearest even, quiet NaN payload preserved',persistentActivationCache=False);return body,report

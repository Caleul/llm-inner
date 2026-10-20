"""Embed unrolled F32 addition/BF16 rounding directly in the owning function."""
import json
from pathlib import Path
from qwen_arm_code_blob import assemble


def emit(output,width,left,right,result,*,left_f64=False):
    if not isinstance(width,int) or width<1:raise ValueError('Complete positive residual width required')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    instructions=['.text','mrs x23, fpcr','mov x24, #0x03000000','msr fpcr, x24','mov w10, #0x7fff','mov w11, #0xffff0000']
    for i in range(width):
        instructions+=['ldr d0, [x21], #8','fcvt s0, d0'] if left_f64 else ['ldr s0, [x21], #4']
        instructions+=['ldr s1, [x20], #4','fadd s0, s0, s1','fmov w9, s0','ubfx w12, w9, #16, #1','add w9, w9, w10','add w9, w9, w12','and w9, w9, w11','str w9, [x22], #4']
    instructions+=['msr fpcr, x23'];source=output/'residual.asm';source.write_text('\n'.join(instructions)+'\n');blob,report=assemble(source)
    body=f'let mut {result}=[0.0f32;{width}];unsafe{{std::arch::asm!('+json.dumps('.incbin "'+str(blob.resolve())+'"')+f',inout("x21") {left}.as_ptr()=>_,inout("x20") {right}.as_ptr()=>_,inout("x22") {result}.as_mut_ptr()=>_,lateout("x23") _,lateout("x24") _,clobber_abi("C"),options(nostack));}}\n'
    report.update(width=width,leftDtype='F64' if left_f64 else 'F32',rightDtype='F32',outputDtype='BF16 expanded to F32',persistentActivationCache=False,externalMathCalls=False)
    return body,report

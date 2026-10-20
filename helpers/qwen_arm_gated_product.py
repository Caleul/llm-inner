"""Own F32 SiLU/product and BF16 output rounding as unrolled ARM math."""
import json
from pathlib import Path
from qwen_arm_code_blob import assemble


def emit(output,width=6144):
    if not isinstance(width,int) or width<1:raise ValueError('Complete positive gate width required')
    output=Path(output);output.mkdir(parents=True,exist_ok=True);lines=['.text','mrs x23, fpcr','mov x24, #0x03000000','msr fpcr, x24','mov w10, #0x7fff','mov w11, #0xffff0000']
    for i in range(width):
        lines+=['ldr s0, [x21], #4','ldr s1, [x20], #4','fmul s0, s0, s1','ldr d1, [x25], #8','fcvt s1, d1','fmul s0, s0, s1','fmov w9, s0','ubfx w12, w9, #16, #1','add w9, w9, w10','add w9, w9, w12','and w9, w9, w11','str w9, [x22], #4']
    lines+=['msr fpcr, x23'];source=output/'gated-product.asm';source.write_text('\n'.join(lines)+'\n');blob,report=assemble(source)
    body=f'assert_eq!(projected_z.len(),{width});assert_eq!(sigmoid.len(),{width});assert_eq!(head_norm.len(),{width});let mut gated_values=vec![0.0f32;{width}];unsafe{{std::arch::asm!('+json.dumps('.incbin "'+str(blob.resolve())+'"')+',inout("x21") projected_z.as_ptr()=>_,inout("x20") sigmoid.as_ptr()=>_,inout("x25") head_norm.as_ptr()=>_,inout("x22") gated_values.as_mut_ptr()=>_,lateout("x23") _,lateout("x24") _,clobber_abi("C"),options(nostack));}\n'
    report.update(width=width,outputDtype='BF16 expanded to F32',intermediateSiluDtype='F32',persistentActivationCache=False);return body,report

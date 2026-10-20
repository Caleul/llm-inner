"""Own unrolled F32 wire to BF16 conversion before any context computation."""
import json
from pathlib import Path
from qwen_arm_code_blob import assemble


def emit(output,width):
    if type(width) is not int or width<1:raise ValueError('Complete positive embedding width required')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    lines=['.text','mov w10,#0x7fff','mov w11,#0xffff0000','mov w14,#0x7f800000']
    for i in range(width):
        lines+=['ldr w9,[x21],#4','and w13,w9,#0x7fffffff','cmp w13,w14',f'b.ls Lround{i}',
                'and w9,w9,w11','orr w9,w9,#0x00400000',f'b Lstore{i}',f'Lround{i}:',
                'ubfx w12,w9,#16,#1','add w9,w9,w10','add w9,w9,w12','and w9,w9,w11',
                f'Lstore{i}:','str w9,[x22],#4']
    source=output/'entry.asm';source.write_text('\n'.join(lines)+'\n');blob,report=assemble(source)
    body=f'assert_eq!(input.len(),{width});let mut converted=vec![0.0f32;{width}];unsafe{{core::arch::asm!('+json.dumps('.incbin "'+str(blob.resolve())+'"')+',inout("x21") input.as_ptr()=>_,inout("x22") converted.as_mut_ptr()=>_,clobber_abi("C"),options(nostack));}let input=&converted[..];'
    report.update(width=width,inputDtype='F32 wire',outputDtype='BF16 words expanded to F32',rounding='nearest even; quiet NaN payload preserved; integer conversion independent of FPCR',persistentActivationCache=False)
    return body,report

"""Build-time incorporation of fixed compiled mathematical GPU bodies."""
import hashlib
from pathlib import Path
from qwen_compiled_metal_exp import source


def emit(archive,kernel,input_count,output_count,group_count,threads=256):
    if kernel not in ('qwen_fixed_sdpa_vector','qwen_fixed_bf16_scalar','qwen_archive_exp','qwen_fixed_delta','qwen_archive_sigmoid','qwen_bf16_swiglu','qwen_single_attention','qwen_bf16_attention_gate','qwen_fixed_rms','qwen_fixed_conv_silu','qwen_fixed_qmm_reduce','qwen_fixed_rope','qwen_fixed_attention_scores','qwen_fixed_causal_softmax','qwen_fixed_attention_values','qwen_fixed_embedding','qwen_fixed_residual','qwen_fixed_gated_product') or any(not isinstance(x,int) or x<1 for x in (input_count,output_count,group_count,threads)):
        raise ValueError('Fixed validated numerical kernel geometry required')
    template=source(archive,cache_pipeline=True).replace('v_Expfloat32float32',kernel)
    declarations=template[:template.index('unsafe fn evaluate')].replace('use std::io::{Read,Write};','').replace('unsafe fn ','#[inline(always)]\nunsafe fn ')
    body=template[template.index('    let pool='):template.index('\nfn main()')];body=body[:body.rfind('}')]
    body=f'assert_eq!(input.len(),{input_count});\n'+body
    body=body.replace('let outgoing=send_length(device,sel("newBufferWithLength:options:"),bytes,0);',f'let outgoing=send_length(device,sel("newBufferWithLength:options:"),{output_count}*4,0);')
    body=body.replace('width:input.len()',f'width:{group_count}*{threads}').replace('width:256',f'width:{threads}')
    body=body.replace('as *const f32,input.len()',f'as *const f32,{output_count}')
    begin=body.index('    send_set_bytes(encoder');end=body.index('    send_dispatch(encoder',begin);body=body[:begin]+body[end:]
    report={'kernel':kernel,'inputCoordinates':input_count,'outputCoordinates':output_count,
        'compiledArchiveSha256':hashlib.sha256(Path(archive).read_bytes()).hexdigest(),'runtimeShaderCompilation':False,'persistentActivationCache':False,'immutableSystemPipelineCached':True}
    return declarations,body,report

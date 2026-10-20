"""Own head-local RMS and precise SiLU gate inside full attention closure."""
import hashlib
from pathlib import Path
from qwen_arm_store_output import write_arm_store_output
from qwen_compile_store import CompileStore
from qwen_embedded_math import emit as emit_gpu
from qwen_gated_norm import normalize


def emit(reader,sigmoid_archive,output,*,layer=0):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    tensor=f'language_model.model.layers.{layer}.linear_attn.norm.weight'
    data,start,info=reader.tensors[tensor]
    if info['dtype']!='BF16' or info['shape']!=[128]:raise ValueError('Actual complete gated norm coefficients required')
    coefficients=bytes(data[start:start+256]);inputs=tuple(f'X{i+1}' for i in range(6144));database=output/'compiler.sqlite'
    provenance={'dtype':'BF16','gammaSha256':hashlib.sha256(coefficients).hexdigest(),'generatorSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with CompileStore(database,inputs,provenance) as store:outputs=normalize(store,reader,tensor,inputs)
    rust=output/'head-norm.rs';report=write_arm_store_output(rust,database,outputs)
    text=rust.read_text();begin=text.index('{',text.index('pub fn predict_all_logits'));cpu=text[begin+1:text.rfind('}')]
    decl,gpu,gpu_report=emit_gpu(sigmoid_archive,'qwen_archive_sigmoid',6144,6144,6144,1)
    body='let attention_input=['+','.join(f'attention_values[{i}] as f64' for i in range(6144))+'];\n'
    body+='let head_norm={let input=&attention_input[..];'+cpu+'};\n'
    body+='let sigmoid=unsafe{let input=&projected_z[..];'+gpu+'};\n'
    body+='let gate_saved:u64;unsafe{core::arch::asm!("mrs {saved},fpcr","msr fpcr,{mode}",saved=out(reg) gate_saved,mode=in(reg) 0x03000000u64);}\n'
    elements=[]
    for i in range(6144):
        elements.append(f'{{let silu=projected_z[{i}]*sigmoid[{i}];let product=silu*(head_norm[{i}] as f32);let w=product.to_bits();f32::from_bits(w.wrapping_add(32767+((w>>16)&1))&0xffff0000)}}')
    body+='let gated_values=['+','.join(elements)+'];\n'
    body+='unsafe{core::arch::asm!("msr fpcr,{saved}",saved=in(reg) gate_saved);}\n'
    report.update(scope='All48 gated norm heads, bound inside embedding closure by owner',wholeModelAdmitted=False,sigmoid=gpu_report,coefficientsSha256=provenance['gammaSha256'])
    return decl,body,report

"""Compile first-layer residual, post-attention RMS, MLP and final residual.

This emits all producers inside the same owning original-embedding function.
Projection and activation loops run only in this build-time generator.
"""
import hashlib
from pathlib import Path
from qwen_arm_closed_output import write_arm_outputs
from qwen_arm_residual import emit as emit_residual
from qwen_embedded_math import emit as emit_math
from qwen_embedded_projection import emit as emit_projection
from qwen_metal_swiglu import source as swiglu_source
from qwen_metal_unrolled_qmv import source as qmv_source
from qwen_rms_checkpoint import pin_gamma
from qwen_self_contained_run import timed


def rounded_add(left,right):
    return '{let v=('+left+')+('+right+');let w=v.to_bits();f32::from_bits(w.wrapping_add(32767+((w>>16)&1))&0xffff0000)}'


def emit(reader,program,compiler,output,*,cache_constants=False,layer=0):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);prefix=f'language_model.model.layers.{layer}.'
    post_program,gamma_report=pin_gamma(program,reader,prefix+'post_attention_layernorm.weight',retarget=True)
    norm=output/'post-norm.rs';norm_report=write_arm_outputs(norm,post_program,joint=True,hardware_boundaries=True,code_blob=True)
    text=norm.read_text();begin=text.index('{',text.index('pub fn predict_all_logits'));cpu=text[begin+1:text.rfind('}')]
    body,residual_report=emit_residual(output/'residual',5120,'input','outputs','residual',left_f64=True)
    body+='let post_input=['+','.join(f'residual[{i}] as f64' for i in range(5120))+'];\n'
    body+='let post_norm={let input=&post_input[..];'+cpu+'};\n'
    body+='let post_values=['+','.join(f'post_norm[{i}] as f32' for i in range(5120))+'];\n'
    reports=[];declarations=None
    for name in ('gate','up'):
        folder=output/name;folder.mkdir(exist_ok=True);metal=folder/'projection.metal';archive=folder/'projection.archive';metal.write_text(qmv_source(5120,17408))
        _,metrics=timed([str(Path(compiler).resolve()),str(metal),str(archive),'qwen_fixed_qmv',f'qwen.first.mlp.{name}'],stderr_path=folder/'archive.log',timeout=300)
        decl,gpu,report=emit_projection(reader,prefix+'mlp.'+name+'_proj.weight',archive,folder,5120,17408,cache_constants=cache_constants)
        if declarations is not None and declarations!=decl:raise ValueError('Incompatible MLP framework bindings')
        declarations=decl;report['compileArchive']=metrics;reports.append(report)
        body+=f'let mlp_{name}=unsafe{{let input=&post_values[..];'+gpu+'};\n'
    folder=output/'swiglu';folder.mkdir(exist_ok=True);metal=folder/'swiglu.metal';archive=folder/'swiglu.archive';metal.write_text(swiglu_source(17408))
    _,swiglu_metrics=timed([str(Path(compiler).resolve()),str(metal),str(archive),'qwen_bf16_swiglu','qwen.first.mlp.swiglu'],stderr_path=folder/'archive.log',timeout=300)
    decl,gpu,swiglu_report=emit_math(archive,'qwen_bf16_swiglu',34816,17408,68,256)
    if declarations!=decl:raise ValueError('Incompatible SwiGLU framework bindings')
    body+='let mut swiglu_input=Vec::with_capacity(34816);swiglu_input.extend_from_slice(&mlp_gate);swiglu_input.extend_from_slice(&mlp_up);\n'
    body+='let swiglu_values=unsafe{let input=&swiglu_input[..];'+gpu+'};\n'
    folder=output/'down';folder.mkdir(exist_ok=True);metal=folder/'projection.metal';archive=folder/'projection.archive';metal.write_text(qmv_source(17408,5120))
    _,down_metrics=timed([str(Path(compiler).resolve()),str(metal),str(archive),'qwen_fixed_qmv','qwen.first.mlp.down'],stderr_path=folder/'archive.log',timeout=300)
    decl,gpu,down_report=emit_projection(reader,prefix+'mlp.down_proj.weight',archive,folder,17408,5120,cache_constants=cache_constants)
    if declarations!=decl:raise ValueError('Incompatible down projection bindings')
    body+='let mlp_down=unsafe{let input=&swiglu_values[..];'+gpu+'};\n'
    final_body,final_report=emit_residual(output/'final-residual',5120,'residual','mlp_down','final_residual')
    body+=final_body+'let outputs=final_residual.to_vec();\n'
    down_report['compileArchive']=down_metrics;swiglu_report['compileArchive']=swiglu_metrics
    report={'scope':'First layer residual/RMS/full MLP/final residual, original dependency closure supplied by owner','wholeModelAdmitted':False,'postNorm':norm_report,'residual':residual_report,'finalResidual':final_report,'gammaCertificate':gamma_report,'projections':reports+[down_report],'swiglu':swiglu_report,'inputWidth':5120,'intermediateWidth':17408,'outputWidth':5120}
    return declarations,body,report

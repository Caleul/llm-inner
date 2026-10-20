"""Own original RMS and all QKV/Z/A/B projections of first linear layer."""
import argparse
import hashlib
import json
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_arm_closed_output import write_arm_outputs
from qwen_embedded_projection import emit
from qwen_embedding_input import entry
from qwen_metal_unrolled_qmv import source
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_rms_checkpoint import pin_gamma
from qwen_self_contained_run import timed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','norm','archive_compiler','output'):p.add_argument(key,type=Path)
    p.add_argument('--cache-constants',action='store_true')
    p.add_argument('--normalize-qkv',action='store_true')
    p.add_argument('--delta',action='store_true')
    p.add_argument('--exp-binary',type=Path)
    p.add_argument('--exp-archive',type=Path)
    p.add_argument('--attention-output',action='store_true')
    p.add_argument('--sigmoid-archive',type=Path)
    p.add_argument('--complete-layer',action='store_true')
    p.add_argument('--layer',type=int,default=0)
    p.add_argument('--emit-only',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.delta and (not a.normalize_qkv or not a.exp_binary or not a.exp_archive):raise ValueError('Delta requires complete QKV normalization and certified compiled exp artifacts')
    if a.attention_output and (not a.delta or not a.sigmoid_archive):raise ValueError('Complete attention output requires closed delta and certified sigmoid archive')
    if a.complete_layer and not a.attention_output:raise ValueError('Complete layer requires closed complete attention')
    raw_bytes=a.norm.read_bytes();raw=json.loads(raw_bytes)
    program=ScalarProgram(tuple(raw['inputs']),tuple(map(tuple,raw['definitions'])),tuple(raw['outputs'])).validate()
    if len(program.inputs)!=5120 or len(program.outputs)!=5120:raise ValueError('Complete RMS original-input closure required')
    norm=a.output/'norm.rs';report={'scope':'Complete first linear attention QKV/Z/A/B from original embeddings, one position',
        'wholeModelAdmitted':False,'originalInputCoordinates':5120,'outputCoordinates':16480,
        'inputProgramSha256':hashlib.sha256(raw_bytes).hexdigest(),'checkpointConfigSha256':hashlib.sha256((a.checkpoint/'config.json').read_bytes()).hexdigest()}
    with QwenQ4Checkpoint(a.checkpoint) as reader:
        config=reader.config.get('text_config',reader.config)
        expected_geometry={'hidden_size':5120,'intermediate_size':17408,'linear_num_key_heads':16,'linear_num_value_heads':48,'linear_key_head_dim':128,'linear_value_head_dim':128,'linear_conv_kernel_dim':4,'rms_norm_eps':1e-6}
        if any(config.get(key)!=value for key,value in expected_geometry.items()):raise ValueError('Different architecture/dtype geometry requires a new numerical certificate')
        if not 0<=a.layer<config['num_hidden_layers'] or (a.layer+1)%config['full_attention_interval']==0:raise ValueError('Actual linear decoder layer required; full attention has a different dependency stage')
        program,report['baseGammaCertificate']=pin_gamma(program,reader,'language_model.model.layers.0.input_layernorm.weight')
        program,report['inputGammaCertificate']=pin_gamma(program,reader,f'language_model.model.layers.{a.layer}.input_layernorm.weight',retarget=a.layer!=0)
    report['layerIndex']=a.layer
    report['normEmission']=write_arm_outputs(norm,program,joint=True,hardware_boundaries=True,code_blob=True)
    if a.norm.read_bytes()!=raw_bytes:raise RuntimeError('RMS descriptor changed during compilation')
    cpu=norm.read_text();body=cpu[cpu.index('pub fn predict_all_logits'):]
    body=body[:body.rfind('result}')].replace('pub fn predict_all_logits(input:&[f64])->[f64;5120]','pub fn predict_linear_inputs(input:&[f64])->Vec<f32>')
    body=body.replace('assert_eq!(input.len(),5120);','assert_eq!(input.len(),5120);'+entry(5120),1)
    report['embeddingInputDtype']='BF16, converted explicitly from F32 wire values before RMS'
    body+='let normalized=['+','.join(f'result[{i}] as f32' for i in range(5120))+'];\n'
    reports=[];declarations=None
    with QwenQ4Checkpoint(a.checkpoint) as reader:
        for name,rows in (('qkv',10240),('z',6144),('a',48),('b',48)):
            folder=a.output/name;folder.mkdir(exist_ok=True);metal=folder/'projection.metal';archive=folder/'projection.archive'
            metal.write_text(source(5120,rows))
            _,metrics=timed([str(a.archive_compiler.resolve()),str(metal),str(archive),'qwen_fixed_qmv',f'qwen.first.{name}'],stderr_path=folder/'archive.log',timeout=300)
            decl,gpu,item=emit(reader,f'language_model.model.layers.{a.layer}.linear_attn.in_proj_'+name+'.weight',archive,folder,5120,rows,cache_constants=a.cache_constants)
            if declarations is not None and declarations!=decl:raise ValueError('Incompatible framework binding declarations')
            declarations=decl;item['compileArchive']=metrics;reports.append(item)
            body+=f'let projected_{name}=unsafe{{let input=&normalized[..];'+gpu+'};\n'
    if a.normalize_qkv:
        from qwen_linear_qkv_prefix import emit as emit_prefix
        with QwenQ4Checkpoint(a.checkpoint) as reader:prefix_body,prefix_report=emit_prefix(reader,a.output/'normalized-qkv',layer=a.layer)
        body+='let qkv_input=['+','.join(f'projected_qkv[{i}] as f64' for i in range(10240))+'];\n'
        body+='let normalized_qkv={let input=&qkv_input[..];'+prefix_body+'};\n'
        body+='let projected_qkv=['+','.join(f'normalized_qkv[{i}] as f32' for i in range(10240))+'];\n'
        report['normalizedQkvEmission']=prefix_report
        report['scope']='Original-input RMS, all QKV/Z/A/B, full causal convolution and Q/K normalization, one position'
    if a.delta:
        from qwen_linear_gates import emit as emit_gates
        from qwen_embedded_math import emit as emit_math
        from qwen_metal_unrolled_delta import source as delta_source
        with QwenQ4Checkpoint(a.checkpoint) as reader:gate_cpu,gate_decl,gate_gpu,gate_report=emit_gates(reader,a.exp_binary,a.exp_archive,a.output/'gates',layer=a.layer)
        if gate_decl!=declarations:raise ValueError('Incompatible gate framework bindings')
        body+='let gate_input=['+','.join(f'projected_{name}[{i}] as f64' for name in ('a','b') for i in range(48))+'];\n'
        body+='let gate_products={let input=&gate_input[..];'+gate_cpu+'};\n'
        body+='let decay_input=['+','.join(f'gate_products[{i}] as f32' for i in range(48))+'];\n'
        body+='let decay=unsafe{let input=&decay_input[..];'+gate_gpu+'};\n'
        folder=a.output/'delta';folder.mkdir(exist_ok=True);metal=folder/'delta.metal';archive=folder/'delta.archive'
        metal.write_text(delta_source(1,include_final_state=False))
        _,archive_metrics=timed([str(a.archive_compiler.resolve()),str(metal),str(archive),'qwen_fixed_delta','qwen.first.delta'],stderr_path=folder/'archive.log',timeout=300)
        delta_decl,delta_gpu,delta_report=emit_math(archive,'qwen_fixed_delta',10336,6144,6144,32)
        if delta_decl!=declarations:raise ValueError('Incompatible delta framework bindings')
        body+='let delta_input=['+','.join([f'projected_qkv[{i}]' for i in range(10240)]+[f'decay[{i}]' for i in range(48)]+[f'gate_products[{i+48}] as f32' for i in range(48)])+'];\n'
        body+='let attention_values=unsafe{let input=&delta_input[..];'+delta_gpu+'};\n'
        if a.attention_output:
            from qwen_linear_gated_output import emit as emit_gated_output
            with QwenQ4Checkpoint(a.checkpoint) as reader:
                gate_decl,gate_body,gated_report=emit_gated_output(reader,a.sigmoid_archive,a.output/'gated-output',layer=a.layer)
                if gate_decl!=declarations:raise ValueError('Incompatible gated output framework bindings')
                body+=gate_body
                folder=a.output/'out-projection';folder.mkdir(exist_ok=True);metal=folder/'projection.metal';archive=folder/'projection.archive'
                metal.write_text(source(6144,5120))
                _,out_archive_metrics=timed([str(a.archive_compiler.resolve()),str(metal),str(archive),'qwen_fixed_qmv','qwen.first.attention.output'],stderr_path=folder/'archive.log',timeout=300)
                out_decl,out_gpu,out_report=emit(reader,f'language_model.model.layers.{a.layer}.linear_attn.out_proj.weight',archive,folder,6144,5120,cache_constants=a.cache_constants)
                if out_decl!=declarations:raise ValueError('Incompatible output projection framework bindings')
            body+='let outputs=unsafe{let input=&gated_values[..];'+out_gpu+'};'
            report['gatedOutput']=gated_report;report['outProjection']=out_report;report['outProjection']['compileArchive']=out_archive_metrics
        else:
            body+='let mut outputs=Vec::with_capacity(12288);outputs.extend_from_slice(&attention_values);outputs.extend_from_slice(&projected_z);'
        report.update(outputCoordinates=12288,scope='Original embedding closure through first complete causal convolution/QK/gates/delta, one position',gates=gate_report,delta=delta_report)
        report['delta']['compileArchive']=archive_metrics
        if a.attention_output:report.update(outputCoordinates=5120,scope='Complete first linear attention output from original embeddings, all48 value heads and5120 output coordinates, one position')
    else:
        body+='let mut outputs=Vec::with_capacity(16480);'
        for name in ('qkv','z','a','b'):body+=f'outputs.extend_from_slice(&projected_{name});'
    if a.complete_layer:
        from qwen_linear_mlp import emit as emit_mlp
        with QwenQ4Checkpoint(a.checkpoint) as reader:mlp_decl,mlp_body,mlp_report=emit_mlp(reader,program,a.archive_compiler,a.output/'mlp',cache_constants=a.cache_constants,layer=a.layer)
        if mlp_decl!=declarations:raise ValueError('Incompatible full-layer framework bindings')
        body+=mlp_body;report['mlp']=mlp_report;report['scope']=f'Complete decoder layer{a.layer} from its complete5120 input coordinates, one position; original model input closure only when composed with preceding layers'
    body+='outputs}\n'
    harness='use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%(5120*4),0);for row in b.chunks_exact(5120*4){let x:Vec<f64>=row.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap()) as f64).collect();let y=predict_linear_inputs(&x);let mut out=Vec::new();for v in y{out.extend_from_slice(&v.to_le_bytes());}std::io::stdout().write_all(&out).unwrap();}}'
    rust=a.output/'linear-inputs.rs';rust.write_text(declarations+body+harness)
    if not a.emit_only:
        _,report['compile']=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(a.output/'linear-inputs')],stderr_path=a.output/'compile.log',timeout=900)
    report['status']='emitted' if a.emit_only else 'compiled'
    report['projections']=reports;report['sourceSha256']=hashlib.sha256(rust.read_bytes()).hexdigest()
    (a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

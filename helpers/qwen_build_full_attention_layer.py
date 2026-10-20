"""Own a complete actual full-attention decoder layer for one position.

This bounded component retains Q/K dependencies and nonfinite score behavior.
It does not admit remaining layers, final logits or the full context domain.
"""
import argparse,hashlib,json,struct,math
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_arm_closed_output import write_arm_outputs
from qwen_arm_store_output import write_arm_store_output
from qwen_compile_store import CompileStore
from qwen_embedded_math import emit as emit_math
from qwen_embedded_projection import emit as emit_projection
from qwen_embedding_input import entry
from qwen_head_rms import normalize
from qwen_linear_mlp import emit as emit_mlp
from qwen_metal_single_attention import source as attention_source
from qwen_metal_swiglu import source as gate_source
from qwen_metal_unrolled_qmv import source as projection_source
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_rms_checkpoint import pin_gamma
from qwen_self_contained_run import timed


def body_of(path):
    text=path.read_text();begin=text.index('{',text.index('pub fn predict_all_logits'));return text[begin+1:text.rfind('}')]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','norm','archive_compiler','output'):p.add_argument(key,type=Path)
    p.add_argument('--layer',type=int,default=3);p.add_argument('--emit-only',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    raw=json.loads(a.norm.read_text());program=ScalarProgram(tuple(raw['inputs']),tuple(map(tuple,raw['definitions'])),tuple(raw['outputs'])).validate();prefix=f'language_model.model.layers.{a.layer}.'
    report={'scope':f'Complete full-attention decoder layer{a.layer} from5120 layer input coordinates, one position','wholeModelAdmitted':False,'layerIndex':a.layer,'inputCoordinates':5120,'outputCoordinates':5120,'checkpointConfigSha256':hashlib.sha256((a.checkpoint/'config.json').read_bytes()).hexdigest()}
    def archive(folder,source,kernel):
        folder.mkdir(parents=True,exist_ok=True);metal=folder/'kernel.metal';compiled=folder/'kernel.archive';metal.write_text(source)
        _,metrics=timed([str(a.archive_compiler.resolve()),str(metal),str(compiled),kernel,f'qwen.layer{a.layer}.{folder.name}'],stderr_path=folder/'archive.log',timeout=300);return compiled,metrics
    with QwenQ4Checkpoint(a.checkpoint) as reader:
        c=reader.config['text_config']
        if (c['hidden_size'],c['intermediate_size'],c['num_attention_heads'],c['num_key_value_heads'],c['head_dim'],c['rms_norm_eps'])!=(5120,17408,24,4,256,1e-6) or not 0<=a.layer<c['num_hidden_layers'] or (a.layer+1)%c['full_attention_interval']:raise ValueError('Actual full-attention geometry required')
        program,report['baseGammaCertificate']=pin_gamma(program,reader,'language_model.model.layers.0.input_layernorm.weight')
        program,report['inputGammaCertificate']=pin_gamma(program,reader,prefix+'input_layernorm.weight',retarget=True)
        norm=a.output/'norm.rs';report['normEmission']=write_arm_outputs(norm,program,joint=True,hardware_boundaries=True,code_blob=True)
        body=entry(5120)+'let result={'+body_of(norm)+'};\n';body+='let normalized=['+','.join(f'result[{i}] as f32' for i in range(5120))+'];\n'
        projections=[];declarations=None
        for name,rows in (('q',12288),('k',1024),('v',1024)):
            folder=a.output/name;compiled,metrics=archive(folder,projection_source(5120,rows),'qwen_fixed_qmv')
            decl,gpu,item=emit_projection(reader,prefix+'self_attn.'+name+'_proj.weight',compiled,folder,5120,rows,cache_constants=True)
            if declarations is not None and decl!=declarations:raise ValueError('Incompatible framework declarations')
            declarations=decl;item['compileArchive']=metrics;projections.append(item);body+=f'let projected_{name}=unsafe{{let input=&normalized[..];'+gpu+'};\n'
        gamma_bounds={}
        for name in ('q','k'):
            tensor=prefix+'self_attn.'+name+'_norm.weight';data,start,info=reader.tensors[tensor]
            if info['dtype']!='BF16' or info['shape']!=[256]:raise ValueError('Complete full-attention gamma required')
            weights=[struct.unpack('<f',struct.pack('<I',reader.stored(tensor,i)<<16))[0] for i in range(256)]
            if any(not math.isfinite(v) or abs(v)>16 for v in weights):raise ValueError('Position0 simplification requires finite bounded head gamma')
            gamma_bounds[name]={'maxAbs':max(map(abs,weights)),'sha256':hashlib.sha256(bytes(data[start:start+512])).hexdigest()}
        report['position0RopeCertificate']={'position':0,'scope':'Single key only, complete normalized Q/K dependencies retained','headGammaBounds':gamma_bounds,'finiteHeadCoordinatesBound':256,'singleKeyFiniteSoftmax':1,'nonfiniteScorePropagated':True,'fullContextAdmitted':False}
        head_folder=a.output/'head-norm';head_folder.mkdir();head_inputs=tuple(f'X{i+1}' for i in range(7168));database=head_folder/'compiler.sqlite'
        provenance={'dtype':'BF16','configSha256':report['checkpointConfigSha256'],'layer':a.layer,'generatorSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        with CompileStore(database,head_inputs,provenance) as store:
            head_outputs=normalize(store,reader,prefix+'self_attn.q_norm.weight',head_inputs[:6144],heads=24)+normalize(store,reader,prefix+'self_attn.k_norm.weight',head_inputs[6144:],heads=4)
        head_rust=head_folder/'head.rs';report['headNorm']=write_arm_store_output(head_rust,database,head_outputs)
        selection=[f'projected_q[{h*512+i}] as f64' for h in range(24) for i in range(256)]+[f'projected_k[{i}] as f64' for i in range(1024)]
        body+='let head_input=['+','.join(selection)+'];let head_output={let input=&head_input[..];'+body_of(head_rust)+'};\n'
        body+='let mut attention_input=vec!['+','.join(f'head_output[{i}] as f32' for i in range(7168))+'];attention_input.extend_from_slice(&projected_v);\n'
        compiled,metrics=archive(a.output/'attention',attention_source(),'qwen_single_attention');decl,gpu,item=emit_math(compiled,'qwen_single_attention',8192,6144,24,32)
        if decl!=declarations:raise ValueError('Incompatible attention declarations')
        item['compileArchive']=metrics;report['attention']=item;body+='let attention_output=unsafe{let input=&attention_input[..];'+gpu+'};\n'
        body+='let mut gate_input=vec!['+','.join(f'projected_q[{h*512+256+i}]' for h in range(24) for i in range(256))+'];gate_input.extend_from_slice(&attention_output);\n'
        compiled,metrics=archive(a.output/'gate',gate_source(6144,gate_only=True),'qwen_bf16_attention_gate');decl,gpu,item=emit_math(compiled,'qwen_bf16_attention_gate',12288,6144,24,256)
        if decl!=declarations:raise ValueError('Incompatible gate declarations')
        item['compileArchive']=metrics;report['gate']=item;body+='let gated_values=unsafe{let input=&gate_input[..];'+gpu+'};\n'
        folder=a.output/'o';compiled,metrics=archive(folder,projection_source(6144,5120),'qwen_fixed_qmv');decl,gpu,item=emit_projection(reader,prefix+'self_attn.o_proj.weight',compiled,folder,6144,5120,cache_constants=True)
        if decl!=declarations:raise ValueError('Incompatible output declarations')
        item['compileArchive']=metrics;projections.append(item);body+='let outputs=unsafe{let input=&gated_values[..];'+gpu+'};\n'
        decl,mlp,report['mlp']=emit_mlp(reader,program,a.archive_compiler,a.output/'mlp',cache_constants=True,layer=a.layer)
        if decl!=declarations:raise ValueError('Incompatible MLP declarations')
        body+=mlp+'outputs';report['projections']=projections
    source=declarations+'pub fn predict_linear_inputs(input:&[f64])->Vec<f32>{assert_eq!(input.len(),5120);'+body+'}\n'
    source+='use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%(5120*4),0);for row in b.chunks_exact(5120*4){let input:Vec<f64>=row.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap()) as f64).collect();let output=predict_linear_inputs(&input);let mut out=Vec::new();for v in output{out.extend_from_slice(&v.to_le_bytes());}std::io::stdout().write_all(&out).unwrap();}}'
    rust=a.output/'linear-inputs.rs';rust.write_text(source);report['sourceSha256']=hashlib.sha256(source.encode()).hexdigest()
    if not a.emit_only:_,report['compile']=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(a.output/'linear-inputs')],stderr_path=a.output/'compile.log',timeout=1800)
    report['status']='emitted' if a.emit_only else 'compiled';(a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()

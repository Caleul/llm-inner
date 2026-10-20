"""Emit a complete context full-attention layer with embedded fixed math."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_metal_rms import source as rms_source
from qwen_metal_unrolled_qmm import source,partitions,reduction_source
from qwen_embedded_math import emit as math_emit
from qwen_embedded_projection import emit as projection_emit
from qwen_self_contained_run import timed,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','archive_compiler','input_reference','output_reference','output'):p.add_argument(key,type=Path)
    p.add_argument('--layer',type=int,default=3)
    p.add_argument('--metal-elementwise',action='store_true')
    p.add_argument('--reuse-coefficients-from',type=Path)
    p.add_argument('--own-payload-from',type=Path)
    p.add_argument('--emit-only',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    coefficient_sources=None
    if a.reuse_coefficients_from:
        from qwen_executable_payload import layout
        previous=json.loads(a.reuse_coefficients_from.read_text());records,_=layout(previous['nativeConstants'])
        if previous['checkpointConfigSha256']!=digest(a.checkpoint/'config.json'):raise ValueError('Reusable coefficients belong to another checkpoint')
        coefficient_sources={v['sourceSha256']:Path(v['path']) for v in records}
    im=json.loads(a.input_reference.with_suffix('.json').read_text());om=json.loads(a.output_reference.with_suffix('.json').read_text());n=im['positions']
    if not 1<=n<=16 or not 0<=a.layer<64 or a.layer%4!=3 or im['prefixLayers']!=a.layer or om['prefixLayers']!=a.layer+1 or om['positions']!=n or im['gatedDeltaPackedEffective'] is not False or om['gatedDeltaPackedEffective'] is not False:raise ValueError('Pinned adjacent fixed-context prefixes at a full-attention layer required; geometry1..16 candidate, admission separate')
    if im['checkpointConfigSha256']!=om['checkpointConfigSha256'] or digest(a.checkpoint/'config.json')!=im['checkpointConfigSha256']:raise ValueError('Checkpoint config differs')
    with np.load(a.input_reference) as z:x=(z['expected'].astype(np.uint32)<<16).view(np.float32);original_input=z['inputF32'].view(np.uint32).copy()
    with np.load(a.output_reference) as z:
        expected=z['expected'].astype(np.uint32)<<16
        if not np.array_equal(original_input,z['inputF32'].view(np.uint32)):raise ValueError('Prefix references use different original embeddings')
    if x.shape!=expected.shape or x.shape!=(im['cases'],n*5120):raise ValueError('Complete ordered layer input/output required')
    prefix=f'language_model.model.layers.{a.layer}.';reports=[];math_reports=[]
    def archive(shader,kernel,folder):
        folder.mkdir(parents=True,exist_ok=True);metal=folder/'math.metal';binary=folder/'math.archive';metal.write_text(shader)
        timed([str(a.archive_compiler.resolve()),str(metal.resolve()),str(binary.resolve()),kernel,kernel],stderr_path=folder/'archive.log',timeout=600)
        return binary
    def project(reader,tensor,width,rows,inputs,name):
        folder=a.output/name
        old=f'Size{{width:{rows}*32,height:1,depth:1}},Size{{width:32,height:1,depth:1}}'
        if n==1:
            from qwen_metal_unrolled_qmv import source as qmv_source
            kernel='qwen_fixed_qmv';shader=qmv_source(width,rows);split=1;dispatch=old;backend='native-single-vector-QMV'
        elif n<13:
            from qwen_metal_unrolled_qmv_wide import source as wide_source
            kernel='qwen_fixed_qmv_wide';shader=wide_source(width,rows,n,input_storage='f32');split=1
            tiles=(n+4)//5;nv=(n+tiles-1)//tiles
            dispatch=f'Size{{width:{(n+nv-1)//nv}*64,height:{(rows+7)//8},depth:1}},Size{{width:64,height:1,depth:1}}';backend='native-wide-QMV'
        else:
            kernel='qwen_fixed_qmm';shader=source(width,rows,n,input_storage='f32');split=partitions(width,rows,n)
            dispatch=f'Size{{width:{((rows+31)//32)*128},height:{(n+31)//32},depth:{split}}},Size{{width:128,height:1,depth:1}}';backend='native-QMM'
        binary=archive(shader,kernel,folder)
        decl,gpu,meta=projection_emit(reader,tensor,binary,folder,width,rows,cache_constants=True,coefficient_sources=coefficient_sources)
        gpu=gpu.replace('qwen_fixed_qmv',kernel)
        if gpu.count(old)!=1:raise ValueError('Fixed dispatch not found')
        gpu=gpu.replace(old,dispatch)
        gpu=gpu.replace(f'{rows}*4,0)',f'{split*n*rows}*4,0)').replace(f'as *const f32,{rows})',f'as *const f32,{split*n*rows})')
        fragment=f'let partial=unsafe{{let input=&{inputs}[..];{gpu}}};'
        final='partial'
        if split>1:
            red=archive(reduction_source(split,n*rows),'qwen_fixed_qmm_reduce',folder/'reduce')
            _,reduce,reduce_meta=math_emit(red,'qwen_fixed_qmm_reduce',split*n*rows,n*rows,n*rows,32)
            final='unsafe{let input=&partial[..];'+reduce+'}'
            meta['reduction']=reduce_meta
        meta['partitions']=split
        meta['backend']=backend
        return decl,fragment+f'let {name}={final};',meta
    with QwenQ4Checkpoint(a.checkpoint) as reader:
        def gamma(name,width):
            data,start,info=reader.tensors[prefix+name]
            if info['dtype']!='BF16' or info['shape']!=[width]:raise ValueError('Complete gamma required')
            return np.frombuffer(bytes(data[start:start+width*2]),dtype='<u2').tolist()
        arc=archive(rms_source(gamma('input_layernorm.weight',5120),heads=n),'qwen_fixed_rms',a.output/'norm')
        declarations,norm,meta=math_emit(arc,'qwen_fixed_rms',n*5120,n*5120,n,1024);math_reports.append(meta)
        from qwen_context_embedding_input import emit as embedding_emit
        if a.metal_elementwise:
            from qwen_context_elementwise import emit as elementwise_emit
            _,embedding,embedding_report=elementwise_emit(archive,a.output/'embedding-input','embedding',n*5120,['input'],'converted')
            embedding+='let input=&converted[..];'
        else:embedding,embedding_report=embedding_emit(a.output/'embedding-input',n*5120)
        body='pub fn predict_vectors(input:&[f32])->Vec<f32>{'+embedding+'let normalized=unsafe{'+norm+'};'
        for name,rows in (('q',12288),('k',1024),('v',1024)):
            decl,fragment,meta=project(reader,prefix+f'self_attn.{name}_proj.weight',5120,rows,'normalized','projected_'+name)
            if decl!=declarations:raise ValueError('Projection framework differs')
            body+=fragment;reports.append(meta)
        from qwen_metal_rope import source as rope_source
        for name,heads in (('q',24),('k',4)):
            shader=rms_source(gamma(f'self_attn.{name}_norm.weight',256),threads=64,heads=n*heads)
            if name=='q':
                if shader.count('input+=row.x*256u;')!=1:raise ValueError('Q head input layout missing')
                shader=shader.replace('input+=row.x*256u;','input+=row.x*512u;')
            arc=archive(shader,'qwen_fixed_rms',a.output/('head-norm-'+name))
            _,norm,meta=math_emit(arc,'qwen_fixed_rms',n*(12288 if name=='q' else 1024),n*heads*256,n*heads,64);math_reports.append(meta)
            body+=f'let normalized_{name}=unsafe{{let input=&projected_{name}[..];'+norm+'};'
            arc=archive(rope_source(n,heads),'qwen_fixed_rope',a.output/('rope-'+name))
            _,rope,meta=math_emit(arc,'qwen_fixed_rope',n*heads*256,n*heads*256,(n*heads*256+255)//256,256);math_reports.append(meta)
            body+=f'let rotary_{name}=unsafe{{let input=&normalized_{name}[..];'+rope+'};'
        body+=f'let mut attention_input=Vec::with_capacity({n*8192});'
        for t in range(n):
            for name,width in (('rotary_q',6144),('rotary_k',1024),('projected_v',1024)):
                body+=f'attention_input.extend_from_slice(&{name}[{t*width}..{(t+1)*width}]);'
        if n<=5:
            from qwen_metal_fixed_sdpa_vector import source as vector_source
            arc=archive(vector_source(n),'qwen_fixed_sdpa_vector',a.output/'attention-vector')
            _,gpu,meta=math_emit(arc,'qwen_fixed_sdpa_vector',n*8192,n*6144,24*n,1024)
            math_reports.append(meta)
            body+='let attention_values=unsafe{let input=&attention_input[..];'+gpu+'};'
        else:
            from qwen_metal_attention_scores import source as scores_source,mma_source
            from qwen_metal_causal_softmax import source as softmax_source
            from qwen_metal_attention_values import source as values_source
            score_shader=mma_source(n) if n==16 else scores_source(n)
            score_groups=24 if n==16 else 24*((n+4)//5)*((n+3)//4)
            for name,shader,kernel,ic,oc,gc,threads,inp in (
                ('scores',score_shader,'qwen_fixed_attention_scores',n*8192,24*n*n,score_groups,128,'attention_input'),
                ('probabilities',softmax_source(n),'qwen_fixed_causal_softmax',24*n*n,24*n*n,24*n,32,'scores'),
                ('attention_values',values_source(n),'qwen_fixed_attention_values',24*n*n+n*8192,n*6144,24*8,128,'values_input')):
                if name=='attention_values':body+='let mut values_input=probabilities;values_input.extend_from_slice(&attention_input);'
                arc=archive(shader,kernel,a.output/name);_,gpu,meta=math_emit(arc,kernel,ic,oc,gc,threads);math_reports.append(meta)
                if name=='attention_values':gpu=gpu.replace('width:192*128,height:1,depth:1','width:8*128,height:24,depth:1')
                body+=f'let {name}=unsafe{{let input=&{inp}[..];'+gpu+'};'
        body+=f'let mut gate_input=Vec::with_capacity({n*12288});'
        for h in range(n*24):body+=f'gate_input.extend_from_slice(&projected_q[{h*512+256}..{(h+1)*512}]);'
        body+='gate_input.extend_from_slice(&attention_values);'
        from qwen_metal_swiglu import source as swiglu_source
        arc=archive(swiglu_source(n*6144,gate_only=True),'qwen_bf16_attention_gate',a.output/'gate')
        _,gpu,meta=math_emit(arc,'qwen_bf16_attention_gate',n*12288,n*6144,(n*6144+255)//256,256);math_reports.append(meta)
        body+='let gated_values=unsafe{let input=&gate_input[..];'+gpu+'};'
        decl,fragment,meta=project(reader,prefix+'self_attn.o_proj.weight',6144,5120,'gated_values','attention_output');body+=fragment;reports.append(meta)
        from qwen_arm_residual import emit as residual_emit
        if a.metal_elementwise:
            _,residual,meta=elementwise_emit(archive,a.output/'residual','residual',n*5120,['input','attention_output'],'residual')
        else:residual,meta=residual_emit(a.output/'residual',n*5120,'input','attention_output','residual')
        body+=residual;math_reports.append(meta)
        arc=archive(rms_source(gamma('post_attention_layernorm.weight',5120),heads=n),'qwen_fixed_rms',a.output/'post-norm')
        _,norm,meta=math_emit(arc,'qwen_fixed_rms',n*5120,n*5120,n,1024);body+='let post_values=unsafe{let input=&residual[..];'+norm+'};';math_reports.append(meta)
        for name in ('gate','up'):
            decl,fragment,meta=project(reader,prefix+f'mlp.{name}_proj.weight',5120,17408,'post_values','mlp_'+name);body+=fragment;reports.append(meta)
        arc=archive(swiglu_source(n*17408),'qwen_bf16_swiglu',a.output/'swiglu')
        _,gpu,meta=math_emit(arc,'qwen_bf16_swiglu',2*n*17408,n*17408,(n*17408+255)//256,256);math_reports.append(meta)
        body+='let mut swiglu_input=mlp_gate;swiglu_input.extend_from_slice(&mlp_up);let swiglu_values=unsafe{let input=&swiglu_input[..];'+gpu+'};'
        decl,fragment,meta=project(reader,prefix+'mlp.down_proj.weight',17408,5120,'swiglu_values','mlp_down');body+=fragment;reports.append(meta)
        if a.metal_elementwise:
            _,residual,meta=elementwise_emit(archive,a.output/'final-residual','residual',n*5120,['residual','mlp_down'],'final_residual')
        else:residual,meta=residual_emit(a.output/'final-residual',n*5120,'residual','mlp_down','final_residual')
        body+=residual+'final_residual.to_vec()}';math_reports.append(meta)
    from qwen_compose_decoder_prefix import cache_command_queues
    body,queue_report=cache_command_queues(body)
    count=n*5120
    harness=r'use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%(COUNT*4),0);for tile in b.chunks_exact(COUNT*4){let input:Vec<f32>=tile.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();let started=std::time::Instant::now();let result=predict_vectors(&input);eprintln!("{{\"forwardSeconds\":{}}}",started.elapsed().as_secs_f64());for v in result{std::io::stdout().write_all(&v.to_le_bytes()).unwrap();}}}'.replace('COUNT',str(count))
    from qwen_context_arm_blobs import expand
    rust=a.output/'context.rs';rust_source,arm_report=expand(declarations+body+harness);rust.write_text(rust_source)
    if a.emit_only:
        report={'scope':'Complete mathematical decoder body emitted from pinned native inputs; executable parity not yet admitted','status':'emitted-unvalidated','wholeModelAdmitted':False,'completeLayer':True,'layerIndex':a.layer,'positions':n,'sourceSha256':digest(rust),'checkpointConfigSha256':digest(a.checkpoint/'config.json'),'projections':reports,'metalElementwise':a.metal_elementwise,'persistentActivationCache':False,'runtimeShaderCompilation':False}
        from qwen_executable_payload import incorporated_files
        report['incorporatedFiles']=incorporated_files(rust_source)
        (a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'layerIndex':a.layer,'status':report['status'],'sourceSha256':report['sourceSha256']}));return
    payload_records=None;payload_report=None
    if a.own_payload_from:
        from qwen_context_payload import prepare,finish
        if not a.metal_elementwise:raise ValueError('Compact validated elementwise backend required for payload candidates')
        raw_rust=a.output/'context-math.rs';raw_rust.write_text(rust_source)
        prepared,payload_records,payload_size,payload_report=prepare(rust_source,a.own_payload_from)
        if payload_report['checkpointConfigSha256']!=digest(a.checkpoint/'config.json'):raise ValueError('Payload checkpoint differs')
        rust.write_text(prepared)
    _,compile_metrics=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(a.output/'context')],stderr_path=a.output/'compile.log',timeout=900)
    if payload_records is not None:payload_report['ownExecutablePayload']=finish(a.output/'context',payload_records,payload_size,a.own_payload_from)
    raw,run=timed([str((a.output/'context').resolve())],data=x.tobytes(),stderr_path=a.output/'run.log',timeout=900);actual=np.frombuffer(raw,dtype=np.uint32).reshape(expected.shape);bad=np.argwhere(actual!=expected)
    report={'scope':f'Complete full-attention decoder layer{a.layer} from full layer inputs; original embedding closure requires prefix composition','wholeModelAdmitted':False,'positions':n,'layerIndex':a.layer,'completeLayer':True,'originalEmbeddingClosure':False,'comparisons':int(actual.size),'divergences':int(len(bad)),'firstDivergences':bad[:12].tolist(),'sourceSha256':digest(rust),'binarySha256':digest(a.output/'context'),'binaryBytes':(a.output/'context').stat().st_size,'checkpointConfigSha256':digest(a.checkpoint/'config.json'),'inputReferenceSha256':digest(a.input_reference),'outputReferenceSha256':digest(a.output_reference),'projections':reports,'math':math_reports,'embeddingInput':embedding_report,'commandQueueCache':queue_report,'inlineArmInstructionLengths':arm_report,'compile':compile_metrics,'run':run,'persistentActivationCache':False,'runtimeShaderCompilation':False,'metalElementwise':a.metal_elementwise}
    report['ownPayload']=payload_report
    if payload_records is not None:report.update(rawSourcePath=str(raw_rust.resolve()),rawSourceSha256=digest(raw_rust))
    np.savez(a.output/'actual.npz',actualF32Words=actual,expectedF32Words=expected);(a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if len(bad):raise SystemExit(1)

if __name__=='__main__':main()

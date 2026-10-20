"""Compile original embedding RMS and four first-layer projections for QMM contexts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_metal_rms import source as rms_source
from qwen_metal_unrolled_qmm import source, partitions, reduction_source
from qwen_embedded_math import emit as math_emit
from qwen_embedded_projection import emit as projection_emit
from qwen_self_contained_run import timed, digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','archive_compiler','reference','output'):p.add_argument(key,type=Path)
    p.add_argument('--exp-binary',type=Path)
    p.add_argument('--exp-archive',type=Path)
    p.add_argument('--sigmoid-archive',type=Path)
    p.add_argument('--layer',type=int,default=0)
    p.add_argument('--cache-command-queues',action='store_true')
    p.add_argument('--metal-elementwise',action='store_true')
    p.add_argument('--metal-bf16-gates',action='store_true')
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
    ref=json.loads(a.reference.with_suffix('.json').read_text());n=ref['sequenceLength']
    if not 1<=n<262144:raise ValueError('Complete context reference required')
    if not 0<=a.layer<64 or (a.layer+1)%4==0:raise ValueError('Actual linear decoder layer required')
    prefix=f'language_model.model.layers.{a.layer}.'
    if ref.get('layerIndex',0)!=a.layer:raise ValueError('Native reference layer differs')
    if ref['delta'] and (not a.exp_binary or not a.exp_archive or not ref.get('originalDeltaKernel')):raise ValueError('Certified exp and original native delta reference required')
    if ref['attentionOutput'] and not a.sigmoid_archive:raise ValueError('Certified precise F32 sigmoid required')
    with np.load(a.reference) as r:x=r['inputF32'];expected=r['expected'].astype(np.uint32)<<16
    output_width=5120 if ref['attentionOutput'] else 12288 if ref['delta'] else 16480
    if x.dtype!=np.float32 or x.shape!=(len(x),n*5120) or expected.shape!=(len(x),n*output_width):raise ValueError('Complete embeddings and outputs required')
    reports=[]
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
        for tensor,expected_hash in ref['tensorSha256'].items():
            data,start,info=reader.tensors[tensor]
            length=info['data_offsets'][1]-info['data_offsets'][0]
            if hashlib.sha256(data[start:start+length]).hexdigest()!=expected_hash:
                raise ValueError('Reference checkpoint tensor differs: '+tensor)
        data,start,info=reader.tensors[prefix+'input_layernorm.weight']
        if info['dtype']!='BF16' or info['shape']!=[5120]:raise ValueError('Complete native gamma required')
        gamma=np.frombuffer(bytes(data[start:start+10240]),dtype='<u2').tolist()
        norm_archive=archive(rms_source(gamma,heads=n),'qwen_fixed_rms',a.output/'norm')
        declarations,norm,norm_meta=math_emit(norm_archive,'qwen_fixed_rms',n*5120,n*5120,n,1024)
        from qwen_context_embedding_input import emit as embedding_emit
        if a.metal_elementwise:
            from qwen_context_elementwise import emit as elementwise_emit
            _,embedding,embedding_report=elementwise_emit(archive,a.output/'embedding-input','embedding',n*5120,['input'],'converted')
            embedding+='let input=&converted[..];'
        else:embedding,embedding_report=embedding_emit(a.output/'embedding-input',n*5120)
        body=f'pub fn predict_vectors(input:&[f32])->Vec<f32>{{{embedding}let normalized=unsafe{{{norm}}};'
        for name,rows in (('qkv',10240),('z',6144),('a',48),('b',48)):
            decl,fragment,meta=project(reader,prefix+f'linear_attn.in_proj_{name}.weight',5120,rows,'normalized','projected_'+name)
            if decl!=declarations:raise ValueError('Framework bindings differ')
            body+=fragment;reports.append(meta)
        qkv_reports=[]
        if ref['normalizedQkv']:
            from qwen_metal_convolution import source as convolution_source
            data,start,info=reader.tensors[prefix+'linear_attn.conv1d.weight']
            if info['dtype']!='BF16' or info['shape']!=[10240,4,1]:raise ValueError('Complete convolution coefficients required')
            weights=np.frombuffer(bytes(data[start:start+81920]),dtype='<u2').reshape(10240,4).tolist()
            cv=archive(convolution_source(weights,positions=n),'qwen_fixed_conv_silu',a.output/'convolution')
            _,conv,cv_meta=math_emit(cv,'qwen_fixed_conv_silu',n*10240,n*10240,(n*10240+255)//256,256)
            body+='let convolved=unsafe{let input=&projected_qkv[..];'+conv+'};'
            qkv_reports.append(cv_meta)
            for name,offset,scale in (('q',0,1/128),('k',2048,0.08837890625)):
                word=int(np.array([scale],dtype=np.float32).view(np.uint32)[0]>>16)
                shader=rms_source([word]*128,eps=1e-6/128,threads=32,heads=n*16)
                old='input+=row.x*128u;'
                if shader.count(old)!=1:raise ValueError('Fixed QK input geometry not found')
                shader=shader.replace(old,f'input+=(row.x/16u)*10240u+(row.x%16u)*128u+{offset}u;')
                binary=archive(shader,'qwen_fixed_rms',a.output/f'norm-{name}')
                _,norm_qk,qk_meta=math_emit(binary,'qwen_fixed_rms',n*10240,n*2048,n*16,32)
                body+=f'let normalized_{name}=unsafe{{let input=&convolved[..];'+norm_qk+'};'
                qkv_reports.append(qk_meta)
        delta_report=None
        if ref['delta']:
            from qwen_linear_gates import emit as gates_emit
            from qwen_metal_unrolled_delta import source as delta_source
            if a.metal_bf16_gates:
                import struct
                from qwen_metal_bf16_gates import gates_source
                gp=prefix+'linear_attn.'
                words=[reader.stored(gp+'A_log',h) for h in range(48)]
                biases=[reader.stored(gp+'dt_bias',h) for h in range(48)]
                raw,coefficient_metrics=timed([str(a.exp_binary.resolve())],data=b''.join(struct.pack('<I',w<<16) for w in words),stderr_path=a.output/'gate-coefficients.log')
                if len(raw)!=192:raise ValueError('Complete gate coefficients required')
                coefficients=list(struct.unpack('<48I',raw))
                gate_archive=archive(gates_source(n,coefficients,biases),'qwen_fixed_bf16_scalar',a.output/'metal-bf16-gates')
                gate_decl,gate_body,gate_report=math_emit(gate_archive,'qwen_fixed_bf16_scalar',n*96,n*96,(n*48+255)//256,256)
                if gate_decl!=declarations:raise ValueError('Gate framework declarations differ')
                gate_report.update(coefficientDerivation=coefficient_metrics,derivedCoefficientWords=coefficients,wholeModelAdmitted=False)
                body+='let mut gate_input=projected_a;gate_input.extend_from_slice(&projected_b);let gates=unsafe{let input=&gate_input[..];'+gate_body+'};'
                body+=f'let mut delta_input=Vec::with_capacity({n*10336});'
                for t in range(n):
                    body+=f'delta_input.extend_from_slice(&normalized_q[{t*2048}..{(t+1)*2048}]);delta_input.extend_from_slice(&normalized_k[{t*2048}..{(t+1)*2048}]);delta_input.extend_from_slice(&convolved[{t*10240+4096}..{(t+1)*10240}]);delta_input.extend_from_slice(&gates[{t*96}..{(t+1)*96}]);'
            else:
                gate_cpu,gate_decl,gate_exp,gate_report=gates_emit(reader,a.exp_binary,a.exp_archive,a.output/'gates',layer=a.layer)
                if gate_decl!=declarations:raise ValueError('Gate framework declarations differ')
                body+=f'let mut delta_input=Vec::with_capacity({n*10336});'
                for t in range(n):
                    values=','.join(f'projected_{name}[{t*48+h}] as f64' for name in ('a','b') for h in range(48))
                    body+='let gates={let input=&['+values+'][..];'+gate_cpu+'};'
                    products=','.join(f'gates[{h}] as f32' for h in range(48))
                    body+='let decay=unsafe{let input=&['+products+'][..];'+gate_exp+'};'
                    body+=f'delta_input.extend_from_slice(&normalized_q[{t*2048}..{(t+1)*2048}]);delta_input.extend_from_slice(&normalized_k[{t*2048}..{(t+1)*2048}]);delta_input.extend_from_slice(&convolved[{t*10240+4096}..{(t+1)*10240}]);delta_input.extend_from_slice(&decay);'
                    body+='delta_input.extend_from_slice(&['+','.join(f'gates[{48+h}] as f32' for h in range(48))+']);'
            binary=archive(delta_source(n,include_final_state=False),'qwen_fixed_delta',a.output/'delta')
            _,delta,delta_report=math_emit(binary,'qwen_fixed_delta',n*10336,n*6144,6144,32)
            body+='let attention_values=unsafe{let input=&delta_input[..];'+delta+'};'
            delta_report['gates']=gate_report
        complete_reports=[]
        if ref['attentionOutput']:
            from qwen_arm_local_copy import emit as copy_emit
            from qwen_arm_gated_product import emit as product_emit
            data,start,info=reader.tensors[prefix+'linear_attn.norm.weight']
            if info['dtype']!='BF16' or info['shape']!=[128]:raise ValueError('Complete gated norm gamma required')
            gamma=np.frombuffer(bytes(data[start:start+256]),dtype='<u2').tolist()
            binary=archive(rms_source(gamma,threads=32,heads=n*48),'qwen_fixed_rms',a.output/'gated-norm')
            _,norm,meta=math_emit(binary,'qwen_fixed_rms',n*6144,n*6144,n*48,32)
            body+='let head_values=unsafe{let input=&attention_values[..];'+norm+'};'
            complete_reports.append(meta)
            if not a.metal_elementwise:
                copy,copy_meta=copy_emit(a.output/'head-copy',[('head_values','F32',0,n*6144)],'head_norm',dtype='F64')
                body+=copy;complete_reports.append(copy_meta)
            _,sigmoid,meta=math_emit(a.sigmoid_archive,'qwen_archive_sigmoid',n*6144,n*6144,n*6144,1)
            body+='let sigmoid=unsafe{let input=&projected_z[..];'+sigmoid+'};'
            if a.metal_elementwise:
                _,product,product_meta=elementwise_emit(archive,a.output/'gated-product','gated_product',n*6144,['projected_z','sigmoid','head_values'],'gated_values')
            else:product,product_meta=product_emit(a.output/'gated-product',n*6144)
            body+=product;complete_reports.extend([meta,product_meta])
            decl,fragment,meta=project(reader,prefix+'linear_attn.out_proj.weight',6144,5120,'gated_values','attention_output')
            if decl!=declarations:raise ValueError('Output framework bindings differ')
            body+=fragment;reports.append(meta)
            if ref['completeLayer']:
                from qwen_arm_residual import emit as residual_emit
                from qwen_metal_swiglu import source as swiglu_source
                if a.metal_elementwise:
                    _,residual,meta=elementwise_emit(archive,a.output/'residual','residual',n*5120,['input','attention_output'],'residual')
                else:residual,meta=residual_emit(a.output/'residual',n*5120,'input','attention_output','residual')
                body+=residual;complete_reports.append(meta)
                data,start,info=reader.tensors[prefix+'post_attention_layernorm.weight']
                if info['dtype']!='BF16' or info['shape']!=[5120]:raise ValueError('Complete post-attention gamma required')
                gamma=np.frombuffer(bytes(data[start:start+10240]),dtype='<u2').tolist()
                binary=archive(rms_source(gamma,heads=n),'qwen_fixed_rms',a.output/'post-norm')
                _,norm,meta=math_emit(binary,'qwen_fixed_rms',n*5120,n*5120,n,1024)
                body+='let post_values=unsafe{let input=&residual[..];'+norm+'};';complete_reports.append(meta)
                for name in ('gate','up'):
                    decl,fragment,meta=project(reader,prefix+f'mlp.{name}_proj.weight',5120,17408,'post_values','mlp_'+name)
                    if decl!=declarations:raise ValueError('MLP framework bindings differ')
                    body+=fragment;reports.append(meta)
                binary=archive(swiglu_source(n*17408),'qwen_bf16_swiglu',a.output/'swiglu')
                _,swiglu,meta=math_emit(binary,'qwen_bf16_swiglu',2*n*17408,n*17408,(n*17408+255)//256,256)
                body+='let mut swiglu_input=mlp_gate;swiglu_input.extend_from_slice(&mlp_up);let swiglu_values=unsafe{let input=&swiglu_input[..];'+swiglu+'};';complete_reports.append(meta)
                decl,fragment,meta=project(reader,prefix+'mlp.down_proj.weight',17408,5120,'swiglu_values','mlp_down')
                if decl!=declarations:raise ValueError('Down projection bindings differ')
                body+=fragment;reports.append(meta)
                if a.metal_elementwise:
                    _,residual,meta=elementwise_emit(archive,a.output/'final-residual','residual',n*5120,['residual','mlp_down'],'final_residual')
                else:residual,meta=residual_emit(a.output/'final-residual',n*5120,'residual','mlp_down','final_residual')
                body+=residual;complete_reports.append(meta)
        # Packing only, with every mathematical producer already defined.
        body+='let mut output=Vec::with_capacity('+str(n*output_width)+');'
        for t in range(n):
            if ref['attentionOutput']:
                name='final_residual' if ref['completeLayer'] else 'attention_output'
                body+=f'output.extend_from_slice(&{name}[{t*5120}..{(t+1)*5120}]);'
                continue
            if ref['delta']:
                body+=f'output.extend_from_slice(&attention_values[{t*6144}..{(t+1)*6144}]);output.extend_from_slice(&projected_z[{t*6144}..{(t+1)*6144}]);'
                continue
            for name,rows in (('qkv',10240),('z',6144),('a',48),('b',48)):
                if name=='qkv' and ref['normalizedQkv']:
                    body+=f'output.extend_from_slice(&normalized_q[{t*2048}..{(t+1)*2048}]);output.extend_from_slice(&normalized_k[{t*2048}..{(t+1)*2048}]);output.extend_from_slice(&convolved[{t*10240+4096}..{(t+1)*10240}]);'
                else:body+=f'output.extend_from_slice(&projected_{name}[{t*rows}..{(t+1)*rows}]);'
        body+='output}\n'
    queue_report=None
    if a.cache_command_queues:
        from qwen_compose_decoder_prefix import cache_command_queues
        body,queue_report=cache_command_queues(body)
    count=n*5120
    harness=f'use std::io::{{Read,Write}};fn main(){{let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%({count}*4),0);for tile in b.chunks_exact({count}*4){{let input:Vec<f32>=tile.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();let started=std::time::Instant::now();let result=predict_vectors(&input);eprintln!("{{{{\\\"forwardSeconds\\\":{{}}}}}}",started.elapsed().as_secs_f64());for v in result{{std::io::stdout().write_all(&v.to_le_bytes()).unwrap();}}}}}}'
    from qwen_context_arm_blobs import expand
    rust=a.output/'context.rs';rust_source,arm_report=expand(declarations+body+harness);rust.write_text(rust_source)
    if a.emit_only:
        report={'scope':'Complete mathematical decoder body emitted from pinned native inputs; executable parity not yet admitted','status':'emitted-unvalidated','wholeModelAdmitted':False,'completeLayer':True,'layerIndex':a.layer,'positions':n,'sourceSha256':digest(rust),'checkpointConfigSha256':digest(a.checkpoint/'config.json'),'projections':reports,'metalElementwise':a.metal_elementwise,'metalBf16Gates':a.metal_bf16_gates,'persistentActivationCache':False,'runtimeShaderCompilation':False}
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
    output,run=timed([str((a.output/'context').resolve())],data=x.astype('<f4').tobytes(),stderr_path=a.output/'run.log',timeout=900)
    actual=np.frombuffer(output,dtype='<u4').reshape(expected.shape);bad=actual!=expected
    report={'scope':'Original embeddings through native RMS and all four first-layer projections; component only','wholeModelAdmitted':False,'positions':n,'comparisons':int(bad.size),'divergences':int(bad.sum()),'firstDivergences':np.argwhere(bad)[:10].tolist(),'normalization':norm_meta,'projections':reports,'compile':compile_metrics,'run':run,'referenceSha256':digest(a.reference),'binarySha256':digest(a.output/'context'),'binaryBytes':(a.output/'context').stat().st_size,'runtimeShaderCompilation':False,'checkpointReadAtRuntime':False}
    report['normalizedQkv']=bool(ref['normalizedQkv']);report['causalConvolutionAndQkNormalization']=qkv_reports
    if ref['normalizedQkv']:report['scope']='Original embeddings through RMS, four Q4 projections, causal convolution and Q/K normalization; component only'
    if ref['delta']:
        report['delta']=delta_report
        report['scope']='Original embeddings through all projections, convolution, Q/K normalization, gates and chronological Delta; first linear attention component only'
    report['completeLayer']=bool(ref['completeLayer']);report['completeAttentionOutput']=bool(ref['attentionOutput']);report['outputAndMlp']=complete_reports
    if ref['attentionOutput']:report['scope']='Original embeddings through first complete linear attention'+('/MLP decoder layer' if ref['completeLayer'] else '')+'; not complete model'
    report['layerIndex']=a.layer;report['originalEmbeddingClosure']=a.layer==0
    report['commandQueueCache']=queue_report
    report['inlineArmInstructionLengths']=arm_report
    report['embeddingInput']=embedding_report
    report['metalElementwise']=a.metal_elementwise
    report['metalBf16Gates']=a.metal_bf16_gates
    report['sourceSha256']=digest(rust)
    report['checkpointConfigSha256']=digest(a.checkpoint/'config.json')
    if a.layer:report['scope']=f'Selected linear decoder layer{a.layer} from its complete inputs; original embedding closure requires ordered composition'
    report['ownPayload']=payload_report
    if payload_records is not None:report.update(rawSourcePath=str(raw_rust.resolve()),rawSourceSha256=digest(raw_rust))
    np.savez(a.output/'actual.npz',actualF32Words=actual,expectedF32Words=expected)
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if bad.any():raise SystemExit(1)


if __name__=='__main__':main()

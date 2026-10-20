"""Emit final RMS and full-context LM projection before last-position selection."""
import argparse,json
from pathlib import Path
import numpy as np
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_metal_rms import source as rms_source
from qwen_metal_unrolled_qmm import source as projection_source
from qwen_embedded_math import emit as math_emit
from qwen_embedded_projection import emit as projection_emit
from qwen_executable_payload import layout,incorporated_files
from qwen_self_contained_run import timed,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','archive_compiler','coefficient_manifest','output'):p.add_argument(name,type=Path)
    p.add_argument('--positions',type=int,default=13)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);n=a.positions;v=248320
    if not 1<=n<262144:raise ValueError('Fixed supported context required before emission')
    previous=json.loads(a.coefficient_manifest.read_text());records,_=layout(previous['nativeConstants']);sources={r['sourceSha256']:Path(r['path']) for r in records}
    if previous['checkpointConfigSha256']!=digest(a.checkpoint/'config.json'):raise ValueError('Coefficient checkpoint differs')
    def archive(shader,kernel,folder):
        folder.mkdir(exist_ok=True);metal=folder/'math.metal';out=folder/'math.archive';metal.write_text(shader)
        timed([str(a.archive_compiler.resolve()),str(metal.resolve()),str(out.resolve()),kernel,kernel],stderr_path=folder/'archive.log');return out
    with QwenQ4Checkpoint(a.checkpoint) as reader:
        data,start,info=reader.tensors['language_model.model.norm.weight']
        if info['dtype']!='BF16' or info['shape']!=[5120]:raise ValueError('Complete final gamma required')
        gamma=np.frombuffer(bytes(data[start:start+10240]),dtype='<u2').tolist();arc=archive(rms_source(gamma,heads=n),'qwen_fixed_rms',a.output/'norm')
        decl,norm,norm_meta=math_emit(arc,'qwen_fixed_rms',n*5120,n*5120,n,1024)
        old=f'Size{{width:{v}*32,height:1,depth:1}},Size{{width:32,height:1,depth:1}}'
        if n==1:
            from qwen_metal_unrolled_qmv import source as qmv_source
            kernel='qwen_fixed_qmv';shader=qmv_source(5120,v);dispatch=old;backend='native-single-vector-QMV'
        elif n<13:
            from qwen_metal_unrolled_qmv_wide import source as wide_source
            kernel='qwen_fixed_qmv_wide';shader=wide_source(5120,v,n,input_storage='f32')
            tiles=(n+4)//5;nv=(n+tiles-1)//tiles
            dispatch=f'Size{{width:{(n+nv-1)//nv}*64,height:{(v+7)//8},depth:1}},Size{{width:64,height:1,depth:1}}';backend='native-wide-QMV'
        else:
            from qwen_metal_unrolled_qmm import partitions
            if partitions(5120,v,n)!=1:raise ValueError('Native final projection partition needs explicit reduction')
            kernel='qwen_fixed_qmm';shader=projection_source(5120,v,n,input_storage='f32')
            dispatch=f'Size{{width:{((v+31)//32)*128},height:{(n+31)//32},depth:1}},Size{{width:128,height:1,depth:1}}';backend='native-QMM'
        arc=archive(shader,kernel,a.output/'lm-head')
        pdecl,gpu,proj_meta=projection_emit(reader,'language_model.lm_head.weight',arc,a.output/'lm-head',5120,v,cache_constants=True,coefficient_sources=sources)
        if pdecl!=decl:raise ValueError('Final ABI differs')
        if gpu.count(old)!=1:raise ValueError('Complete LM dispatch missing')
        gpu=gpu.replace('qwen_fixed_qmv',kernel).replace(old,dispatch).replace(f'{v}*4,0)',f'{n*v}*4,0)').replace(f'as *const f32,{v})',f'as *const f32,{n*v})')
        proj_meta['backend']=backend
        body='pub fn predict_vectors(input:&[f32])->Vec<f32>{let normalized=unsafe{'+norm+'};let all_logits=unsafe{let input=&normalized[..];'+gpu+'};all_logits['+str((n-1)*v)+'..'+str(n*v)+'].to_vec()}'
    from qwen_compose_decoder_prefix import cache_command_queues
    body,queues=cache_command_queues(body);text=decl+body;rust=a.output/'context.rs';rust.write_text(text)
    m={'scope':'Final native RMS and fixed-context LM projection, selecting compile-time last position; decoder input component only','status':'emitted-unvalidated','wholeModelAdmitted':False,'positions':n,'finalProjectionVectorCount':n,'outputCoordinates':v,'sourceSha256':digest(rust),'checkpointConfigSha256':digest(a.checkpoint/'config.json'),'normalization':norm_meta,'projection':proj_meta,'commandQueueCache':queues,'incorporatedFiles':incorporated_files(text)}
    (a.output/'emission.json').write_text(json.dumps(m,indent=2)+'\n');print(json.dumps({'status':m['status'],'finalProjectionVectorCount':n,'outputCoordinates':v}))

if __name__=='__main__':main()

"""Incrementally emit actual ordered decoder components, without admission.

Checkpoint hashes and emitted source hashes protect resume. Inference sources
contain fixed mathematical bodies; the loop here exists only during building.
"""
import argparse,hashlib,json,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from qwen_compose_decoder_prefix import component


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()


def write(path,value):
    temporary=path.with_suffix('.pending.json');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','norm','archive_compiler','primitives','output'):p.add_argument(key,type=Path)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--start',type=int,default=4);p.add_argument('--end',type=int,default=64);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    config=json.loads((a.checkpoint/'config.json').read_text());geometry=config['text_config']
    if not 1<=a.workers<=4:raise ValueError('One to four independent compiler workers required')
    if not 0<=a.start<a.end<=geometry['num_hidden_layers']:raise ValueError('Complete ordered layer range required')
    helper=Path(__file__).resolve().parent
    generator_names=('qwen_build_embedded_linear_inputs.py','qwen_build_full_attention_layer.py','qwen_linear_mlp.py','qwen_linear_qkv_prefix.py','qwen_linear_gates.py','qwen_linear_gated_output.py','qwen_head_rms.py','qwen_arm_residual.py','qwen_metal_swiglu.py','qwen_metal_single_attention.py','qwen_embedded_math.py','qwen_embedded_projection.py')
    provenance={'scope':'Decoder layer emission only; no executable whole-model admission','wholeModelAdmitted':False,'range':[a.start,a.end],'checkpoint':{path.name:digest(path) for path in sorted(a.checkpoint.glob('*.safetensors'))},'configSha256':digest(a.checkpoint/'config.json'),'normSha256':digest(a.norm),'compilerSha256':digest(a.archive_compiler),'generators':{name:digest(helper/name) for name in generator_names}}
    stamps={path:(path.stat().st_size,path.stat().st_mtime_ns) for path in a.checkpoint.glob('*.safetensors')};plan=a.output/'plan.json'
    if plan.exists() and json.loads(plan.read_text())!=provenance:raise ValueError('Incompatible checkpoint/compiler provenance; existing emission not resumed')
    write(plan,provenance);started=time.monotonic();records=[]
    def stable():
        if any((path.stat().st_size,path.stat().st_mtime_ns)!=stamp for path,stamp in stamps.items()):raise RuntimeError('Checkpoint changed during compilation')
        if any(digest(helper/name)!=value for name,value in provenance['generators'].items()):raise RuntimeError('Generator changed during incremental emission')
    def build(index):
        stable();folder=a.output/f'layer{index:04d}';metadata=folder/'emission.json';full=(index+1)%geometry['full_attention_interval']==0
        if not metadata.exists():
            generator='qwen_build_full_attention_layer.py' if full else 'qwen_build_embedded_linear_inputs.py'
            command=[sys.executable,str(helper/generator),str(a.checkpoint.resolve()),str(a.norm.resolve()),str(a.archive_compiler.resolve()),str(folder.resolve()),'--layer',str(index),'--emit-only']
            if not full:command+=['--cache-constants','--normalize-qkv','--delta','--exp-binary',str((a.primitives/'exp/exp').resolve()),'--exp-archive',str((a.primitives/'exp/exp.archive').resolve()),'--attention-output','--sigmoid-archive',str((a.primitives/'sigmoid/sigmoid.archive').resolve()),'--complete-layer']
            with (a.output/f'layer{index:04d}.log').open('w') as log:
                result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError(f'Layer{index} emission failed; see its build log')
        _,_,m=component(folder,index)
        if m['checkpointConfigSha256']!=provenance['configSha256'] or m['status']!='emitted':raise ValueError('Unadmitted full layer emission with exact checkpoint required')
        stable()
        return {'layer':index,'type':'full_attention' if full else 'linear_attention','directory':str(folder),'sourceSha256':m['sourceSha256']}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(build,index):index for index in range(a.start,a.end)}
        for future in as_completed(futures):
            record=future.result();records.append(record);records.sort(key=lambda r:r['layer'])
            report={'status':'emitted' if len(records)==a.end-a.start else 'emitting','scope':provenance['scope'],'wholeModelAdmitted':False,'workers':a.workers,'completedLayers':records,'seconds':time.monotonic()-started}
            write(a.output/'progress.json',report);print(json.dumps({'layer':record['layer'],'completed':len(records),'total':a.end-a.start,'workers':a.workers,'seconds':report['seconds']}),flush=True)

if __name__=='__main__':main()

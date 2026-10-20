"""Re-emit linear gates and retain verified unchanged full-attention producers."""
import argparse,json,shutil,subprocess
from pathlib import Path
from qwen_build_context_model import body
from qwen_self_contained_run import digest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','previous','archive_compiler','coefficient_manifest','exp_binary','exp_archive','sigmoid_archive','output'):p.add_argument(name,type=Path)
    a=p.parse_args();old=json.loads((a.previous/'progress.json').read_text())
    if old['status']!='all64-emitted-unvalidated' or len(old['layers'])!=64:raise ValueError('Complete previous emission required')
    a.output.mkdir(parents=True,exist_ok=True)
    progress={'status':'emitting-unvalidated','positions':13,'wholeModelAdmitted':False,'layers':[],'parentReferenceSha256':old['parentReferenceSha256'],'metalBf16Gates':True}
    for index in range(64):
        root=a.output/f'layer{index}';folder=root/'compiled';folder.mkdir(parents=True,exist_ok=True)
        _,_,previous=body(a.previous/f'layer{index}'/'compiled')
        if previous['checkpointConfigSha256']!=digest(a.checkpoint/'config.json') or previous['layerIndex']!=index:raise ValueError('Producer checkpoint or ordering changed')
        if not (folder/'emission.json').exists():
            if index%4==3:
                for file in ('context.rs','emission.json'):shutil.copyfile(a.previous/f'layer{index}'/'compiled'/file,folder/file)
            else:
                command=['/private/tmp/llm-inner-antigravity-audit/bin/python','helpers/qwen_build_context_linear_inputs.py',str(a.checkpoint),str(a.archive_compiler),str(a.previous/f'layer{index}'/'native'/'reference.npz'),str(folder),'--layer',str(index),'--exp-binary',str(a.exp_binary),'--exp-archive',str(a.exp_archive),'--sigmoid-archive',str(a.sigmoid_archive),'--cache-command-queues','--metal-elementwise','--metal-bf16-gates','--reuse-coefficients-from',str(a.coefficient_manifest),'--emit-only']
                with (root/'emission.log').open('w') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
        _,_,metadata=body(folder)
        if index%4!=3 and not metadata.get('metalBf16Gates'):raise ValueError('Gate backend changed')
        progress['layers'].append({'layerIndex':index,'sourceSha256':metadata['sourceSha256'],'emissionSha256':digest(folder/'emission.json'),'source':str((folder/'context.rs').resolve())})
        (a.output/'progress.json').write_text(json.dumps(progress,indent=2)+'\n');print(json.dumps({'emittedLayers':index+1}),flush=True)
    body(a.previous/'final-output',final=True)
    (a.output/'final-output').mkdir(exist_ok=True)
    for file in ('context.rs','emission.json'):shutil.copyfile(a.previous/'final-output'/file,a.output/'final-output'/file)
    progress['status']='all64-emitted-unvalidated';(a.output/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')

if __name__=='__main__':main()

"""Emit all64 statically closed decoder bodies; no executable admission implied."""
import argparse,json,subprocess
from pathlib import Path
from qwen_self_contained_run import digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','reference','archive_compiler','coefficient_manifest','exp_binary','exp_archive','sigmoid_archive','output'):p.add_argument(key,type=Path)
    p.add_argument('--metal-bf16-gates',action='store_true')
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    reference=json.loads(a.reference.with_suffix('.json').read_text());n=reference['positions']
    if type(n) is not int or not 1<=n<262144 or digest(a.reference)!=reference['referenceSha256']:raise ValueError('Pinned fixed context reference required')
    report={'status':'emitting-unvalidated','positions':n,'wholeModelAdmitted':False,'layers':[],'parentReferenceSha256':digest(a.reference),'metalBf16Gates':a.metal_bf16_gates}
    progress=a.output/'progress.json'
    def run(args,log):
        with log.open('w') as f:subprocess.run(['/private/tmp/llm-inner-antigravity-audit/bin/python',*args],check=True,stdout=f,stderr=subprocess.STDOUT)
    for index in range(64):
        root=a.output/f'layer{index}';root.mkdir(exist_ok=True)
        emitted=root/'compiled'/'emission.json'
        if emitted.exists():
            meta=json.loads(emitted.read_text())
            if meta['sourceSha256']!=digest(root/'compiled'/'context.rs') or meta['checkpointConfigSha256']!=digest(a.checkpoint/'config.json') or meta['layerIndex']!=index or meta['positions']!=n:raise ValueError('Emitted layer provenance changed')
            if index%4!=3 and bool(meta.get('metalBf16Gates'))!=a.metal_bf16_gates:raise ValueError('Emitted gate backend changed')
            for leaf in meta['incorporatedFiles']:
                if digest(Path(leaf['path']))!=leaf['sha256']:raise ValueError('Incorporated mathematical producer changed')
        else:
            common=['helpers/qwen_extract_context_boundary.py',str(a.checkpoint),str(a.reference)]
            if index%4==3:
                for count,label in ((index,'input'),(index+1,'output')):
                    run([*common,str(root/label),'--prefix-layers',str(count)],root/(label+'.log'))
                args=['helpers/qwen_build_context_full_attention.py',str(a.checkpoint),str(a.archive_compiler),str(root/'input'/'reference.npz'),str(root/'output'/'reference.npz'),str(root/'compiled'),'--layer',str(index)]
            else:
                run([*common,str(root/'native'),'--layer',str(index)],root/'native.log')
                args=['helpers/qwen_build_context_linear_inputs.py',str(a.checkpoint),str(a.archive_compiler),str(root/'native'/'reference.npz'),str(root/'compiled'),'--layer',str(index),'--exp-binary',str(a.exp_binary),'--exp-archive',str(a.exp_archive),'--sigmoid-archive',str(a.sigmoid_archive),'--cache-command-queues']
            if index%4!=3 and a.metal_bf16_gates:args.append('--metal-bf16-gates')
            run([*args,'--metal-elementwise','--reuse-coefficients-from',str(a.coefficient_manifest),'--emit-only'],root/'emission.log')
            meta=json.loads(emitted.read_text())
        report['layers'].append({'layerIndex':index,'sourceSha256':meta['sourceSha256'],'emissionSha256':digest(emitted),'source':str((root/'compiled'/'context.rs').resolve())})
        progress.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'emittedLayers':len(report['layers']),'lastLayer':index}),flush=True)
    run(['helpers/qwen_emit_context_final_output.py',str(a.checkpoint),str(a.archive_compiler),str(a.coefficient_manifest),str(a.output/'final-output'),'--positions',str(n)],a.output/'final-output.log')
    report['status']='all64-emitted-unvalidated';progress.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()

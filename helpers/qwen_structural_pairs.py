"""Balanced compile-time composition with parallel independent CAS pairs.

Dependency waves stay ordered. Every interface substitution reaches its fixed
point before the next substitution. Worker results retain source pair order,
so parallel scheduling cannot duplicate a shared decision or rename inputs.
"""
import copy
from concurrent.futures import ProcessPoolExecutor
from qwen_structural_compiler import StructuralCompiler


def _prepare(task):
    index,block,weights,domains,provenance=task
    compiler=StructuralCompiler(block['inputs'],weights=weights,
        producers=block.get('producers'),functions=block.get('functions'),
        domains=domains if index==0 else {},provenance=provenance)
    document=compiler.document(block['outputs'])
    return ({'inputs':tuple(block['inputs']),'outputs':document['outputs']},
            {'pass':'prepare','stage':index,'passes':document['passes']})


def _pair(task):
    index,depth,left,right,domains,provenance,serial=task
    if len(left['outputs'])!=len(right['inputs']):raise ValueError('Incomplete causal interface')
    compiler=StructuralCompiler(left['inputs']+right['inputs'],
        domains={name:domain for name,domain in domains.items() if name in left['inputs']},
        provenance=provenance)
    compiler.serial=serial
    outputs=copy.deepcopy(right['outputs'])
    for name,replacement in zip(right['inputs'],left['outputs']):
        outputs=[compiler.stabilize(compiler._replace_input(value,name,replacement)) for value in outputs]
        compiler.events.append({'pass':'pair-interface-substitution','name':name})
    compiler.inputs=left['inputs'];result=compiler.document(outputs)
    return ({'inputs':left['inputs'],'outputs':result['outputs']},
            {'pass':'pair','depth':depth,'pair':index//2,'passes':result['passes']})


def compose(blocks, *, weights=None, domains=None, provenance=None, workers=1):
    if not blocks:raise ValueError('Complete nonempty architecture required')
    if type(workers) is not int or workers<1:raise ValueError('Positive compiler concurrency required')
    names=[name for block in blocks for name in block['inputs']]
    if len(set(names))!=len(names):raise ValueError('Hygienic stage inputs required')
    domains=dict(domains or {})
    if set(domains)-set(blocks[0]['inputs']):raise ValueError('Only original input domains certified')
    executor=ProcessPoolExecutor(max_workers=workers) if workers>1 else None
    def run(function,tasks):return list(executor.map(function,tasks)) if executor else [function(t) for t in tasks]
    waves=[]
    try:
        results=run(_prepare,[(i,b,weights,domains,provenance) for i,b in enumerate(blocks)])
        prepared=[r[0] for r in results];waves.extend(r[1] for r in results)
        serial=max(int(name[1:]) for name in names)+1;depth=0
        while len(prepared)>1:
            tasks=[(i,depth,prepared[i],prepared[i+1],domains,provenance,serial)
                   for i in range(0,len(prepared)-1,2)]
            results=run(_pair,tasks)
            following=[r[0] for r in results];waves.extend(r[1] for r in results)
            if len(prepared)%2:following.append(prepared[-1])
            prepared=following;depth+=1
    finally:
        if executor:executor.shutdown(wait=True,cancel_futures=True)
    final=prepared[0]
    return {'schemaVersion':1,'inputs':[{'name':name,'dtype':'f64'} for name in final['inputs']],
        'definitions':[],'outputs':final['outputs'],'provenance':provenance or {},
        'compositionWaves':waves,'compositionDepth':depth,'finalArtifactAdmitted':False}

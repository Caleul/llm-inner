"""Admit only a verified first-RMS/first-QKV snapshot into the complete adapter.

No later layer, context, or numeric certificate is inferred from this migration.
The old database stays read-only; unchanged producers and pass events are hashed.
"""
import ast
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from qwen_migrate_identical_reuse import FILES

ARCHITECTURE_FILES=('qwen_complete_architecture.py','qwen_complete_scalar_backend.py',
    'qwen_stream_projection.py','qwen_causal_convolution.py','qwen_qk_normalization.py',
    'qwen_gated_norm.py','qwen_head_rms.py','qwen_delta_recurrence.py')
PINNED_ADAPTERS={
    'qwen_complete_architecture.py':('74ee042775271ab747cd484015082479f377d82e1cbc819a46206812be19a6c3','5bb42f6c366c1db648c35e9e2abc447af67ee4f24edc515cda289e39d846187f'),
    'qwen_complete_scalar_backend.py':('8eec81e95a7f944dfb9b384cf9f9a1406c817612fee7c6ebd195c13d8f4402ac','c123c30dc6a701220c7bd240f777f944cf6f0c445bd2466c2b02ce2ade48eb64'),
}
RMS_NAME='language_model.model.layers.0.input_layernorm.weight'
QKV_NAME='language_model.model.layers.0.linear_attn.in_proj_qkv.weight'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def method(tree,cls,name):
    owner=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
    return next(n for n in owner.body if isinstance(n,ast.FunctionDef) and n.name==name)

def same(a,b):return ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)

def source_proof(before,after):
    before=Path(before);after=Path(after)
    for name,(old_hash,new_hash) in PINNED_ADAPTERS.items():
        if sha(before/name)!=old_hash or sha(after/name)!=new_hash:
            raise ValueError("Adapter source differs from inspected and regression-tested candidate")
    if any((before/name).read_bytes()!=(after/name).read_bytes() for name in FILES):
        raise ValueError('Core compiler changed; early adapter migration is not compatible')
    for name in ARCHITECTURE_FILES[2:]:
        if (before/name).read_bytes()!=(after/name).read_bytes():
            raise ValueError('Persisted numerical producer generator changed: '+name)
    old=ast.parse((before/ARCHITECTURE_FILES[1]).read_text())
    new=ast.parse((after/ARCHITECTURE_FILES[1]).read_text())
    for name in ('require_complete_schedule','project','gated_delta','_unary','_binary','_reduce32'):
        if not same(method(old,'CompleteScalarBackend',name),method(new,'CompleteScalarBackend',name)):
            raise ValueError('First RMS/QKV producer path changed: '+name)
    old_rms=method(old,'CompleteScalarBackend','rms')
    new_rms=method(new,'CompleteScalarBackend','rms')
    old_loop=next(n for n in old_rms.body if isinstance(n,ast.For))
    new_loop=next(n for n in new_rms.body if isinstance(n,ast.For))
    if (ast.unparse(old_loop.target)!='(position, row)' or ast.unparse(old_loop.iter)!='enumerate(rows)'
            or ast.unparse(new_loop.target)!='position' or ast.unparse(new_loop.iter)!='selected'
            or ast.unparse(new_loop.body[0])!='row = rows[position]'
            or not same(ast.Module(body=old_loop.body,type_ignores=[]),
                        ast.Module(body=new_loop.body[1:],type_ignores=[]))):
        raise ValueError('Persisted RMS arithmetic, ordering or stage calculation changed')
    old=ast.parse((before/ARCHITECTURE_FILES[0]).read_text())
    new=ast.parse((after/ARCHITECTURE_FILES[0]).read_text())
    for name in ('checkpoint','tensor_contract','validate_checkpoint'):
        if not same(method(old,'QwenArchitecture',name),method(new,'QwenArchitecture',name)):
            raise ValueError('Checkpoint interpretation changed')
    old_compile=method(old,'QwenArchitecture','compile');new_compile=method(new,'QwenArchitecture','compile')
    old_loop=next(n for n in old_compile.body if isinstance(n,ast.For))
    new_loop=next(n for n in new_compile.body if isinstance(n,ast.For))
    if not same(ast.Module(body=old_loop.body[:4],type_ignores=[]),ast.Module(body=new_loop.body[:4],type_ignores=[])):
        raise ValueError('First decoder dependency prefix changed')
    return {name:sha(after/name) for name in ARCHITECTURE_FILES}


def payload_digest(db):
    digest=hashlib.sha256();counts={}
    for table,columns in (('producers','id,expression,structured'),('passes','id,event')):
        digest.update(table.encode());count=0
        for row in db.execute(f'SELECT {columns} FROM {table} ORDER BY 1'):
            for value in row:
                raw=value if isinstance(value,bytes) else str(value).encode()
                digest.update(len(raw).to_bytes(8,'little'));digest.update(raw)
            count+=1
        counts[table]=count
    return digest.hexdigest(),counts


def migrate(source,destination,before,after,new_provenance,rms_coefficients_sha,*,timeout=120):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if source==destination or destination.exists():raise ValueError('Preserve original and candidate states')
    hashes=source_proof(before,after)
    src=sqlite3.connect(source.as_uri()+'?mode=ro',uri=True,timeout=3);dst=None
    try:
        identity=json.loads(src.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])
        old=identity['provenance']
        if identity['compilerIdentity']!={name:sha(Path(before)/name) for name in FILES}:
            raise ValueError('Original compiler identity mismatch')
        if old['architectureSourceHashes']!={name:sha(Path(before)/name) for name in ARCHITECTURE_FILES}:
            raise ValueError('Original architecture identity mismatch')
        if old['fixedContext']!=1 or new_provenance['fixedContext']!=1:
            raise ValueError('Only the observed first-context prefix can be reused')
        comparable=json.loads(json.dumps(old));candidate=json.loads(json.dumps(new_provenance))
        comparable.pop('architectureSourceHashes');candidate.pop('architectureSourceHashes')
        comparable['numericalSchedules'].pop('lowererSourceHashes')
        candidate['numericalSchedules'].pop('lowererSourceHashes')
        if comparable!=candidate or new_provenance['architectureSourceHashes']!=hashes:
            raise ValueError('Checkpoint, options, schedules or context changed')
        destination.parent.mkdir(parents=True,exist_ok=True);dst=sqlite3.connect(destination)
        deadline=time.monotonic()+timeout
        def progress(*args):
            if time.monotonic()>deadline:raise TimeoutError('Consistent snapshot deadline exceeded')
        src.backup(dst,pages=256,progress=progress,sleep=.05)
        if json.loads(dst.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])!=identity:
            raise ValueError('Snapshot identity changed')
        stages=list(dst.execute('SELECT name,signature,outputs FROM stages ORDER BY name'))
        rms_stage='rms:'+RMS_NAME+':N1:p0'
        if not stages or not any(row[0]==rms_stage for row in stages):raise ValueError('Complete initial RMS stage absent')
        for name,_,outputs in stages:
            if name!=rms_stage and not (name.startswith(QKV_NAME+':row:') and name.rsplit(':',1)[1].isdigit()):
                raise ValueError('Snapshot advanced beyond the admitted first projection')
            values=json.loads(outputs)
            if len(values)!=(5120 if name==rms_stage else 1):raise ValueError('Incomplete persisted stage')
        old_signature=hashlib.sha256(json.dumps({'inputs':identity['inputs'],'weights':rms_coefficients_sha,
            'source':sha(Path(before)/ARCHITECTURE_FILES[1]),'epsilon':1e-6,'fixedContext':1},sort_keys=True).encode()).hexdigest()
        new_signature=hashlib.sha256(json.dumps({'inputs':identity['inputs'],'weights':rms_coefficients_sha,
            'source':hashes[ARCHITECTURE_FILES[1]],'epsilon':1e-6,'fixedContext':1},sort_keys=True).encode()).hexdigest()
        actual=next(row[1] for row in stages if row[0]==rms_stage)
        if actual!=old_signature:raise ValueError('Initial RMS signature or coefficients changed')
        first,counts=payload_digest(dst)
        identity['provenance']=new_provenance
        with dst:
            dst.execute("UPDATE metadata SET value=? WHERE key='provenance'",(json.dumps(identity,sort_keys=True,separators=(',',':')),))
            dst.execute('UPDATE stages SET signature=? WHERE name=?',(new_signature,rms_stage))
        second,after_counts=payload_digest(dst)
        updated=list(dst.execute('SELECT name,signature,outputs FROM stages ORDER BY name'))
        expected=[(n,new_signature if n==rms_stage else sig,out) for n,sig,out in stages]
        if first!=second or counts!=after_counts or updated!=expected:
            raise ValueError('Persisted producers, passes or stage outputs changed')
        report={'originalStatePreserved':True,'payloadSha256Before':first,'payloadSha256After':second,
            'verifiedCounts':counts,'stageCount':len(stages),'updatedSignatureStage':rms_stage,
            'producerExpressionsChanged':False,'stageOutputsChanged':False,'wholeModelParity':False,
            'compatibilityScope':'N1 complete initial RMS and first QKV rows only; later calculations are compiled anew'}
        destination.with_suffix('.migration.json').write_text(json.dumps(report,indent=2)+'\n')
        return report
    finally:
        if dst is not None:dst.close()
        src.close()

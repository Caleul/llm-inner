"""Copy compiler state only when all producer-generating sources are unchanged.

Only frontend assembly, numerical sampling and Metal transport can differ in
this transition. No producer, pass, stage signature or provenance is rewritten.
"""
import hashlib,json,sqlite3,time
from pathlib import Path
from qwen_migrate_symbolic_proposal_cache import data_digest
from qwen_migrate_identical_reuse import FILES

ALLOWED={'qwen_build_frozen_chat_frontend.py','qwen_compile_sampling_key.py',
         'qwen_complete_colab_run.py','qwen_complete_owned_metal.rs'}
ADDED={'qwen_compile_sampling_normalization.py','qwen_compile_sampling_top_p.py',
       'qwen_compile_sampling_categorical.py','qwen_compile_complete_sampler.py',
       'qwen_build_complete_sampler.py','qwen_compile_frozen_sampling.m',
       'qwen_resume_complete_frontend.py'}


def copy_state(source,destination,before,after,manifest,*,timeout=120):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if source==destination or destination.exists():raise ValueError('Preserve original and candidate states')
    before=Path(before);after=Path(after)
    # The exact audited new frontend bytes must match the deployment manifest.
    for name,expected in manifest['candidate'].items():
        if hashlib.sha256((after/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Candidate source identity changed: '+name)
    for name,expected in manifest['original'].items():
        raw=(before/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Original source changed: '+name)
        if name not in ALLOWED and raw!=(after/name).read_bytes():
            raise ValueError('Producer-generating source changed: '+name)
    if set(manifest['candidate'])-set(manifest['original'])!=ADDED:
        raise ValueError('Unexpected additional generator source')
    original_identity={name:hashlib.sha256((before/name).read_bytes()).hexdigest() for name in FILES}
    if any((before/name).read_bytes()!=(after/name).read_bytes() for name in FILES):
        raise ValueError('Core compiler identity changed')
    src=sqlite3.connect(source.as_uri()+'?mode=ro',uri=True,timeout=3);dst=None
    try:
        identity=src.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0]
        if json.loads(identity)['compilerIdentity']!=original_identity:raise ValueError('Persisted core identity differs')
        destination.parent.mkdir(parents=True,exist_ok=True);dst=sqlite3.connect(destination)
        deadline=time.monotonic()+timeout
        def progress(*args):
            if time.monotonic()>deadline:raise TimeoutError('Consistent snapshot deadline exceeded')
        src.backup(dst,pages=256,progress=progress,sleep=.05)
        if dst.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0]!=identity:
            raise ValueError('Snapshot provenance changed')
        first,counts=data_digest(dst)
        # Readback compares the immutable copied state twice; no SQL mutations.
        second,after_counts=data_digest(dst)
        if first!=second or counts!=after_counts:raise ValueError('Snapshot payload changed')
        report={'originalStatePreserved':True,'payloadSha256Before':first,'payloadSha256After':second,
                'verifiedCounts':counts,'producerExpressionsChanged':False,'compilerProvenanceChanged':False,
                'compatibility':'Every model producer-generating source byte-identical; frontend/transport transition only',
                'wholeModelParity':False,'singleCompleteBinaryGenerated':False}
        destination.with_suffix('.resume.json').write_text(json.dumps(report,indent=2)+'\n')
        return report
    finally:
        if dst is not None:dst.close()
        src.close()

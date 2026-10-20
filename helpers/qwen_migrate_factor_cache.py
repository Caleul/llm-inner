"""Copy compatible compiler state for the tested symbolic proof cache only."""
import ast,hashlib,json,sqlite3,time
from pathlib import Path
from qwen_migrate_identical_reuse import FILES

CANDIDATE_SHA='14343cdd13d59f0177591ca953ddfa5a5c44d6fe737191d235105563b6a1bddd'


def identities(before,after):
    old={name:(Path(before)/name).read_bytes() for name in FILES}
    new={name:(Path(after)/name).read_bytes() for name in FILES}
    changed='direct_sympy_strings.py'
    if any(old[name]!=new[name] for name in FILES if name!=changed):
        raise ValueError('Other compiler source changed; state is not compatible')
    if hashlib.sha256(old[changed]).hexdigest()!='bd4ab3202a00b350a19c8efeb894f67b2b5c94769d088079d04b0e63a57623f2':
        raise ValueError('Original cache source identity changed')
    if hashlib.sha256(new[changed]).hexdigest()!=CANDIDATE_SHA:
        raise ValueError('Candidate differs from tested factor-only cache source')
    tree=ast.parse(new[changed]);baseline=ast.parse(old[changed])
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='_factored_simplification_proof')
    if ast.unparse(function.body[-1])!='return sp.factor(value)':
        raise ValueError('Unexpected symbolic cache transformation')
    function.body[-1]=ast.parse('return sp.factor(sp.simplify(sp.factor(value)))').body[0]
    if ast.dump(tree)!=ast.dump(baseline):
        raise ValueError('Candidate differs beyond removal of duplicated cache-miss simplification')
    return ({name:hashlib.sha256(value).hexdigest() for name,value in old.items()},
            {name:hashlib.sha256(value).hexdigest() for name,value in new.items()})


def data_digest(db):
    digest=hashlib.sha256();counts={}
    for table,columns in (('producers','id,expression,structured'),('stages','name,signature,outputs'),('passes','id,event')):
        digest.update(table.encode());count=0
        for row in db.execute(f'SELECT {columns} FROM {table} ORDER BY 1'):
            for item in row:
                raw=item if isinstance(item,bytes) else str(item).encode()
                digest.update(len(raw).to_bytes(8,'little'));digest.update(raw)
            count+=1
        counts[table]=count
    return digest.hexdigest(),counts


def migrate(source,destination,before,after,*,timeout=120):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if destination.exists() or destination==source:raise ValueError('Original and candidate states must be preserved')
    old,new=identities(before,after);src=sqlite3.connect(source.as_uri()+'?mode=ro',uri=True,timeout=3);dst=None
    try:
        identity=json.loads(src.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])
        if identity.get('compilerIdentity')!=old:raise ValueError('Original source provenance mismatch')
        destination.parent.mkdir(parents=True,exist_ok=True);dst=sqlite3.connect(destination)
        deadline=time.monotonic()+timeout
        def progress(*args):
            if time.monotonic()>deadline:raise TimeoutError('Consistent snapshot deadline exceeded')
        src.backup(dst,pages=256,progress=progress,sleep=.05)
        if json.loads(dst.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])!=identity:
            raise ValueError('Snapshot provenance changed')
        first,counts=data_digest(dst);identity['compilerIdentity']=new
        with dst:dst.execute("UPDATE metadata SET value=? WHERE key='provenance'",(json.dumps(identity,sort_keys=True,separators=(',',':')),))
        second,after_counts=data_digest(dst)
        if first!=second or counts!=after_counts:raise ValueError('Compiler payload changed during migration')
        report={'originalStatePreserved':True,'payloadSha256Before':first,'payloadSha256After':second,
                'verifiedCounts':counts,'producerExpressionsChanged':False,'wholeModelParity':False,
                'compatibility':'Only pinned factor-only symbolic cache differs; simplify and numeric certificates remain per occurrence'}
        destination.with_suffix('.migration.json').write_text(json.dumps(report,indent=2)+'\n');return report
    finally:
        if dst is not None:dst.close()
        src.close()

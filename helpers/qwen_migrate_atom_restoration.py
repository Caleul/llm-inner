"""Preserve verified producer state when caching the full symbolic proposal."""
import ast,hashlib,json,sqlite3,time
from pathlib import Path
from qwen_migrate_identical_reuse import FILES

CANDIDATE_SHA='403e078331abdacbc779ee33da0e74be9175827cab48bc1f13c5c514dae39c7c'


def identities(before,after):
    old={name:(Path(before)/name).read_bytes() for name in FILES}
    new={name:(Path(after)/name).read_bytes() for name in FILES}
    changed='direct_sympy_strings.py'
    if any(old[name]!=new[name] for name in FILES if name!=changed):
        raise ValueError('Other compiler source changed; state is not compatible')
    if hashlib.sha256(old[changed]).hexdigest()!='8c515b904d818dd4c3a9b347ce065336ea72a5eafd3b4f50db82da1fd4326669':
        raise ValueError('Original full proposal source changed')
    if hashlib.sha256(new[changed]).hexdigest()!='403e078331abdacbc779ee33da0e74be9175827cab48bc1f13c5c514dae39c7c':
        raise ValueError('Candidate atom restoration source changed')
    baseline=ast.parse(old[changed]);tree=ast.parse(new[changed])
    original=next(node for node in baseline.body if isinstance(node,ast.FunctionDef) and node.name=='factored_simplification')
    index=next(i for i,node in enumerate(tree.body) if isinstance(node,ast.FunctionDef) and node.name=='factored_simplification')
    candidate=tree.body[index]
    expected=["renaming = {replacement: symbol for symbol, replacement in replacements.items()}","if result.is_Atom:\n    return result.xreplace(renaming)","return sp.factor(result.xreplace(renaming))"]
    if [ast.unparse(node) for node in candidate.body[-3:]]!=expected:
        raise ValueError('Unexpected atom restoration transformation')
    if ast.dump(ast.Module(body=candidate.body[:-3],type_ignores=[]))!=ast.dump(ast.Module(body=original.body[:-1],type_ignores=[])):
        raise ValueError('Symbol assumptions or proposal generation changed')
    tree.body[index]=original
    if ast.dump(tree)!=ast.dump(baseline):raise ValueError('Other symbolic compiler transformation changed')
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
                'compatibility':'Only already-factored atomic proposals restored without redundant factor; all composite proposals and occurrence IEEE/domain certificates unchanged'}
        destination.with_suffix('.migration.json').write_text(json.dumps(report,indent=2)+'\n');return report
    finally:
        if dst is not None:dst.close()
        src.close()

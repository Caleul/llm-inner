"""Copy compatible compiler state for the tested symbolic proof cache only."""
import ast,hashlib,json,sqlite3,time
from pathlib import Path
from qwen_migrate_identical_reuse import FILES

CANDIDATE_SHA='bd4ab3202a00b350a19c8efeb894f67b2b5c94769d088079d04b0e63a57623f2'


def identities(before,after):
    old={name:(Path(before)/name).read_bytes() for name in FILES}
    new={name:(Path(after)/name).read_bytes() for name in FILES}
    changed='direct_sympy_strings.py'
    if any(old[name]!=new[name] for name in FILES if name!=changed):
        raise ValueError('Other compiler source changed; state is not compatible')
    if hashlib.sha256(new[changed]).hexdigest()!=CANDIDATE_SHA:
        raise ValueError('Candidate differs from the tested symbolic cache source')
    tree=ast.parse(new[changed]);baseline=ast.parse(old[changed]);kept=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in ('_factored_simplification_proof','factored_simplification'):continue
        if isinstance(node,ast.ImportFrom) and node.module=='functools' and ast.unparse(node)=='from functools import lru_cache':continue
        kept.append(node)
    tree.body=kept
    cls=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=='StringCompiler')
    method=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='_stabilize')
    class RestoreOriginal(ast.NodeTransformer):
        changes=0
        def visit_Assign(self,node):
            if ast.unparse(node)=='simplified = factored_simplification(value)':
                self.changes+=1
                return ast.parse('factored = sp.factor(value)\nsimplified = sp.simplify(factored)').body
            if ast.unparse(node)=='candidate = sp.sstr(simplified)':
                self.changes+=1
                return ast.parse('candidate = sp.sstr(sp.factor(simplified))').body[0]
            return self.generic_visit(node)
    restore=RestoreOriginal();restore.visit(method)
    if restore.changes!=2 or ast.dump(tree)!=ast.dump(baseline):
        raise ValueError('Candidate differs beyond the tested CAS proof cache')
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
                'compatibility':'Only pinned tested CAS proof cache source differs; numeric certificates remain per expression'}
        destination.with_suffix('.migration.json').write_text(json.dumps(report,indent=2)+'\n');return report
    finally:
        if dst is not None:dst.close()
        src.close()

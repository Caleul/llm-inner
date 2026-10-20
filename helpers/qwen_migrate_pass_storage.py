"""Copy compiler state for a proved storage-only pass codec change.

Never mutates the original database. Numeric source changes are rejected.
"""
import ast
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from qwen_compile_store import encode_pass_event,decode_pass_event
from qwen_migrate_identical_reuse import FILES


def identities(before,after):
    before=Path(before);after=Path(after)
    old={name:(before/name).read_bytes() for name in FILES}
    new={name:(after/name).read_bytes() for name in FILES}
    if any(old[name]!=new[name] for name in FILES[1:]):
        raise ValueError('Storage migration cannot change companion compiler semantics')
    old_tree=ast.parse(old[FILES[0]]);new_tree=ast.parse(new[FILES[0]])
    # Admit exactly the codec implementation currently tested, then erase it
    # and restore the sole event insertion to prove the remaining AST identical.
    tested=ast.parse(Path(__file__).with_name(FILES[0]).read_bytes())
    expected={node.name:ast.dump(node,include_attributes=False) for node in tested.body
              if isinstance(node,ast.FunctionDef) and node.name in ('encode_pass_event','decode_pass_event')}
    found={}
    kept=[]
    for node in new_tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in expected:
            found[node.name]=ast.dump(node,include_attributes=False);continue
        if isinstance(node,ast.Import) and ast.unparse(node)=='import zlib':continue
        if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=='PASS_ENCODING':
            if ast.literal_eval(node.value)!=b'QWEN_PASS_Z1\0':raise ValueError('Codec tag changed')
            continue
        if isinstance(node,ast.ClassDef) and node.name=='CompileStore':
            readers=[method for method in node.body if isinstance(method,ast.FunctionDef) and method.name=='pass_events']
            expected_reader=next(method for cls in tested.body if isinstance(cls,ast.ClassDef) and cls.name=='CompileStore'
                for method in cls.body if isinstance(method,ast.FunctionDef) and method.name=='pass_events')
            if len(readers)!=1 or ast.dump(readers[0])!=ast.dump(expected_reader):raise ValueError('Pass reader changed')
            node.body.remove(readers[0])
        kept.append(node)
    if found!=expected:raise ValueError('Untested codec implementation')
    new_tree.body=kept
    class RestoreInsertion(ast.NodeTransformer):
        count=0
        def visit_Call(self,node):
            if isinstance(node.func,ast.Name) and node.func.id=='encode_pass_event':
                if len(node.args)!=1 or ast.unparse(node.args[0])!='event':raise ValueError('Unexpected codec use')
                self.count+=1
                return ast.parse("json.dumps(event,separators=(',',':'))",mode='eval').body
            return self.generic_visit(node)
    transform=RestoreInsertion();new_tree=transform.visit(new_tree)
    if transform.count!=1 or ast.dump(old_tree)!=ast.dump(new_tree):
        raise ValueError('Compiler changed beyond pass storage encoding')
    return ({name:hashlib.sha256(value).hexdigest() for name,value in old.items()},
            {name:hashlib.sha256(value).hexdigest() for name,value in new.items()})


def migrate(source,destination,before,after,*,timeout=60):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if destination.exists() or source==destination:raise ValueError('Original and existing candidate must be preserved')
    old,new=identities(before,after)
    src=sqlite3.connect(source.as_uri()+'?mode=ro',uri=True,timeout=3);dst=None
    try:
        identity=json.loads(src.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])
        if identity.get('compilerIdentity')!=old:raise ValueError('Snapshot source provenance mismatch')
        destination.parent.mkdir(parents=True,exist_ok=True);dst=sqlite3.connect(destination)
        deadline=time.monotonic()+timeout
        def progress(*args):
            if time.monotonic()>deadline:raise TimeoutError('Snapshot deadline exceeded; candidate remains unadmitted')
        src.backup(dst,pages=256,progress=progress,sleep=.05)
        if json.loads(dst.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])!=identity:
            raise ValueError('Snapshot provenance changed')
        before_bytes=after_bytes=count=0;digest=hashlib.sha256()
        with dst:
            for ident,payload in dst.execute('SELECT id,event FROM passes ORDER BY id'):
                event=decode_pass_event(payload);encoded=encode_pass_event(event)
                if decode_pass_event(encoded)!=event:raise ValueError('Lossless pass codec check failed')
                raw=json.dumps(event,separators=(',',':')).encode()
                digest.update(str(ident).encode()+b'\0'+raw+b'\0')
                before_bytes+=len(payload.encode() if isinstance(payload,str) else payload)
                after_bytes+=len(encoded.encode() if isinstance(encoded,str) else encoded);count+=1
                dst.execute('UPDATE passes SET event=? WHERE id=?',(encoded,ident))
            identity['compilerIdentity']=new
            dst.execute("UPDATE metadata SET value=? WHERE key='provenance'",(json.dumps(identity,sort_keys=True,separators=(',',':')),))
        report={'originalStatePreserved':True,'passEvents':count,'decodedPassDigest':digest.hexdigest(),
            'payloadBytesBefore':before_bytes,'payloadBytesAfter':after_bytes,
            'producerExpressionsChanged':False,'sourceCompatibility':'exact AST except tested pass storage codec',
            'wholeModelParity':False}
        destination.with_suffix('.migration.json').write_text(json.dumps(report,indent=2)+'\n')
        return report
    finally:
        if dst is not None:dst.close()
        src.close()

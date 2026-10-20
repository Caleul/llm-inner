"""Preserve and verify compiler state when adding identical-producer reuse.

Only the inspected cache-only source change is admitted. This migration does
not certify numerical producers or promote an executable. Original state is
opened read-only and preserved; interrupted copies remain diagnostic artifacts.
"""
import ast
import hashlib
import json
from pathlib import Path
import sqlite3
import tarfile
import time
from qwen_structural_compiler import bridge
from qwen_structural_inputs import decode,ScalarInputs
from direct_sympy_scalar import dependencies


FILES=('qwen_compile_store.py','qwen_structural_compiler.py','qwen_structural_inputs.py',
       'direct_sympy_strings.py','direct_sympy_conditions.py',
       'direct_sympy_signatures.py','direct_sympy_words.py')


def source_proof(archive):
    with tarfile.open(archive) as stream:
        old={name:stream.extractfile('helpers/'+name).read() for name in FILES}
    current={name:Path(__file__).with_name(name).read_bytes() for name in FILES}
    before=ast.parse(old[FILES[0]])
    after=ast.parse(current[FILES[0]])
    cls=next(node for node in after.body if isinstance(node,ast.ClassDef) and node.name=='CompileStore')
    method=next(node for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='intern')
    blocks=[node for node in method.body if isinstance(node,ast.If) and ast.unparse(node.test)=='not self.compiler.domains']
    if len(blocks)!=1:raise ValueError('Expected cache-only compiler change absent')
    block_digest=hashlib.sha256(ast.unparse(blocks[0]).encode()).hexdigest()
    if block_digest!='b7210d3ad8381a9a648d102cdd5a98d99ff0b02814efac9485b4f4658d3b32eb':
        raise ValueError('Reuse block differs from the inspected implementation')
    method.body.remove(blocks[0])
    if ast.dump(before,include_attributes=False)!=ast.dump(after,include_attributes=False):
        raise ValueError('Compiler changed beyond the inspected reuse block')
    if any(old[name]!=current[name] for name in FILES[1:]):
        raise ValueError('Companion compiler semantics changed')
    return ({name:hashlib.sha256(value).hexdigest() for name,value in old.items()},
            {name:hashlib.sha256(value).hexdigest() for name,value in current.items()})


def migrate(source,destination,archive, *, timeout=30):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if source==destination or destination.exists():raise ValueError('Preserve original and existing candidate states')
    old_identity,new_identity=source_proof(archive)
    src=sqlite3.connect(source.as_uri()+'?mode=ro',uri=True,timeout=3)
    dst=None
    try:
        raw=src.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0]
        identity=json.loads(raw)
        if identity.get('version')!=2 or identity.get('compilerIdentity')!=old_identity:
            raise ValueError('Original compiler-state identity does not match its source snapshot')
        destination.parent.mkdir(parents=True,exist_ok=True)
        dst=sqlite3.connect(destination)
        deadline=time.monotonic()+timeout
        def progress(status,remaining,total):
            if time.monotonic()>deadline:raise TimeoutError('Consistent read-only snapshot not available yet')
        src.backup(dst,pages=256,progress=progress,sleep=.05)
        snapshot=json.loads(dst.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])
        if snapshot!=identity:raise ValueError('Snapshot provenance changed during copy')
        inputs=decode(identity['inputs'])
        offset=inputs.maximum if isinstance(inputs,ScalarInputs) else max(int(name[1:]) for name in inputs)
        count=0
        def resolved(name,consumer):
            if name in inputs:return
            if not name.startswith('X') or not name[1:].isdigit():raise ValueError('External producer dependency')
            ident=int(name[1:])-offset
            if not 0<ident<consumer or not dst.execute('SELECT 1 FROM producers WHERE id=?',(ident,)).fetchone():
                raise ValueError('Missing or noncausal producer dependency')
        for ident,text,structured in dst.execute('SELECT id,expression,structured FROM producers ORDER BY id'):
            node=json.loads(structured)
            if ast.unparse(bridge(node))!=text:raise ValueError('Diagnostic expression differs from authoritative JSON')
            for name in dependencies(text):resolved(name,ident)
            count+=1
        maximum=dst.execute('SELECT MAX(id) FROM producers').fetchone()[0] or 0
        stages=0
        for outputs, in dst.execute('SELECT outputs FROM stages'):
            def check(value):
                if isinstance(value,str):
                    for name in dependencies(value):resolved(name,maximum+1)
                elif isinstance(value,list):
                    for child in value:check(child)
                else:raise ValueError('Invalid persisted stage outputs')
            check(json.loads(outputs));stages+=1
        updated=dict(identity,compilerIdentity=new_identity)
        report={'originalSourceArchiveSha256':hashlib.sha256(Path(archive).read_bytes()).hexdigest(),
                'verifiedProducers':count,'verifiedStages':stages,
                'originalStatePreserved':True,'producerExpressionsChanged':False,
                'wholeModelParity':False,'originalCompilerIdentity':old_identity,
                'currentCompilerIdentity':new_identity}
        with dst:
            dst.execute("UPDATE metadata SET value=? WHERE key='provenance'",
                        (json.dumps(updated,sort_keys=True,separators=(',',':')),))
            dst.execute('INSERT INTO metadata VALUES (?,?)',('reuse-migration',json.dumps(report,sort_keys=True)))
        destination.with_suffix('.migration.json').write_text(json.dumps(report,indent=2)+'\n')
        return report
    finally:
        if dst is not None:dst.close()
        src.close()

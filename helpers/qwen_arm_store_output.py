"""Emit input-only ARM arithmetic from disk-backed compiler closure.

Only currently live scalar producers occupy Python mappings. Reachability and
last use stay in SQLite temporary tables; no graph enters the executable.
"""
import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from direct_sympy_scalar import dependencies
from direct_sympy_strings import syntax
from qwen_arm_closed_output import Lowering,templates
from qwen_arm_code_blob import assemble


def write_arm_store_output(path,database,outputs,*,hardware_boundaries=True):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);outputs=tuple(outputs)
    if not outputs:raise ValueError('At least one output required')
    db=sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True)
    db.execute('PRAGMA cache_size=-32768');db.execute('PRAGMA temp_store=FILE');db.execute('BEGIN')
    temporary=None
    try:
        metadata=json.loads(db.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])
        inputs=tuple(metadata['inputs']);input_set=set(inputs);offset=max((int(n[1:]) for n in inputs),default=0)
        maximum=db.execute('SELECT MAX(id) FROM producers').fetchone()[0] or 0
        db.execute('CREATE TEMP TABLE closure(id INTEGER PRIMARY KEY,visited INTEGER DEFAULT 0,last_use INTEGER NOT NULL)')
        db.execute('CREATE INDEX temp.pending_closure ON closure(visited,id)')
        def depend(text,consumer):
            for name in dependencies(text)-input_set:
                if not name.startswith('X') or not name[1:].isdigit():raise ValueError('Invalid scalar dependency')
                ident=int(name[1:])-offset
                if not 0<ident<consumer:raise ValueError('Unresolved or future scalar dependency')
                db.execute('INSERT INTO closure(id,last_use) VALUES (?,?) ON CONFLICT(id) DO UPDATE SET last_use=MAX(last_use,excluded.last_use)',(ident,consumer))
        for ordinal,output in enumerate(outputs):depend(output,maximum+ordinal+1)
        while True:
            batch=db.execute('SELECT id FROM closure WHERE visited=0 LIMIT 512').fetchall()
            if not batch:break
            for (ident,) in batch:
                row=db.execute('SELECT expression FROM producers WHERE id=?',(ident,)).fetchone()
                if row is None:raise ValueError('Unresolved requested producer')
                depend(row[0],ident);db.execute('UPDATE closure SET visited=1 WHERE id=?',(ident,))
        db.execute('CREATE INDEX temp.expiring_closure ON closure(last_use,id)')
        count=db.execute('SELECT COUNT(*) FROM closure').fetchone()[0]
        math,math_hash=templates(path.parent)
        fd,temporary=tempfile.mkstemp(prefix='closed-store-',suffix='.asm.tmp',dir=path.parent);os.close(fd)
        with open(temporary,'w') as stream:
            lowering=Lowering(stream,inputs,(),math,'Lstore',recycle=True,hardware_boundaries=hardware_boundaries)
            def release(position):
                for (ident,) in db.execute('SELECT id FROM closure WHERE last_use=? ORDER BY id',(position,)):
                    name='X'+str(offset+ident);lowering.free.append(lowering.locals.pop(name))
            for ident,text in db.execute('SELECT p.id,p.expression FROM producers p JOIN closure c ON c.id=p.id ORDER BY p.id'):
                name='X'+str(offset+ident);lowering.locals[name]=lowering.expression(syntax(text));release(ident)
            for ordinal,output in enumerate(outputs):
                value=lowering.expression(syntax(output));lowering.load(value)
                lowering.memory('str','d0','x22',ordinal);lowering.free.append(value);release(maximum+ordinal+1)
            lowering.write('msr fpcr, x23')
        digest=hashlib.sha256()
        with open(temporary,'rb') as stream:
            while chunk:=stream.read(1024*1024):digest.update(chunk)
        assembly=path.parent/('closed-store-'+digest.hexdigest()+'.asm');os.replace(temporary,assembly);temporary=None
        blob,blob_report=assemble(assembly)
        operands='in("x21") input.as_ptr(),in("x20") slots.as_mut_ptr(),in("x22") result.as_mut_ptr(),lateout("x23") _,lateout("x25") _,'
        if hardware_boundaries:operands+='lateout("x24") _,'
        source='#![allow(warnings)]\n#[inline(never)]\npub fn predict_all_logits(input:&[f64])->[f64;'+str(len(outputs))+']{assert_eq!(input.len(),'+str(len(inputs))+');\n'
        source+='let mut slots=[std::mem::MaybeUninit::<f64>::uninit();'+str(lowering.peak)+'];let mut result=[0.0f64;'+str(len(outputs))+'];\n'
        source+='unsafe{std::arch::asm!('+json.dumps('.incbin "'+str(blob.resolve())+'"')+','+operands+'clobber_abi("C"),options(nostack));}result}\n'
        fd,temporary=tempfile.mkstemp(prefix=path.name,suffix='.tmp',dir=path.parent)
        with os.fdopen(fd,'w') as stream:stream.write(source);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary,path);temporary=None
        return {'backend':'embedded ARM64 from disk-backed compiler closure','inputCoordinates':len(inputs),'outputCoordinates':len(outputs),
            'outputFunctions':1,'localProducers':count,'scalarStorageSlots':lowering.peak,'compileTimeCodeBlob':blob_report,'mathTemplateSha256':math_hash,
            'inputOnlyFunctions':True,'runtimeGraph':False,'projectionLoops':False,'externalMathCalls':False,'wholeModelAdmitted':False}
    finally:
        db.close()
        if temporary is not None and Path(temporary).exists():Path(temporary).unlink()

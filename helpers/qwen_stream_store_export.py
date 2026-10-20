"""Export a reachable compiler closure using disk-backed traversal.

The SQLite state is read-only. The emitted JSON is a build descriptor, never
an inference graph. Memory use does not grow with the producer count.
"""
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from direct_sympy_scalar import dependencies
from qwen_structural_compiler import restore
from direct_sympy_strings import syntax
from qwen_structural_inputs import ScalarInputs, decode


def export_closure(database, outputs, destination):
    database=Path(database).resolve();destination=Path(destination)
    outputs=tuple(outputs)
    db=sqlite3.connect(database.as_uri()+'?mode=ro',uri=True)
    db.execute('PRAGMA cache_size=-32768')
    db.execute('PRAGMA temp_store=FILE')
    db.execute('BEGIN')  # Pin a consistent completed-row snapshot during generation.
    try:
        provenance=json.loads(db.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])
        inputs=decode(provenance['inputs']);input_set=inputs if isinstance(inputs,ScalarInputs) else set(inputs)
        offset=inputs.maximum if isinstance(inputs,ScalarInputs) else max((int(name[1:]) for name in inputs),default=0)
        db.execute('CREATE TEMP TABLE reachable(id INTEGER PRIMARY KEY,visited INTEGER NOT NULL DEFAULT 0)')
        db.execute('CREATE INDEX temp.pending_producers ON reachable(visited,id)')
        def add(names,consumer=None):
            for name in (name for name in names if name not in input_set):
                if not name.startswith('X') or not name[1:].isdigit():raise ValueError('Invalid producer dependency')
                ident=int(name[1:])-offset
                if ident<=0 or (consumer is not None and ident>=consumer):
                    raise ValueError('Unresolved or future producer dependency')
                db.execute('INSERT OR IGNORE INTO reachable(id) VALUES (?)',(ident,))
        for output in outputs:add(dependencies(output))
        while True:
            batch=db.execute('SELECT id FROM reachable WHERE visited=0 LIMIT 512').fetchall()
            if not batch:break
            for (ident,) in batch:
                row=db.execute('SELECT expression FROM producers WHERE id=?',(ident,)).fetchone()
                if row is None:raise ValueError('Unresolved requested producer')
                add(dependencies(row[0]),ident)
                db.execute('UPDATE reachable SET visited=1 WHERE id=?',(ident,))
        count=db.execute('SELECT COUNT(*) FROM reachable').fetchone()[0]
        destination.parent.mkdir(parents=True,exist_ok=True)
        temporary=None
        try:
            with tempfile.NamedTemporaryFile(mode='w',dir=destination.parent,prefix=destination.name+'.',suffix='.tmp',delete=False) as stream:
                temporary=Path(stream.name)
                stream.write('{"inputs":'+json.dumps(inputs.descriptor() if isinstance(inputs,ScalarInputs) else inputs)+',"definitions":[')
                first=True
                for ident,expression in db.execute('SELECT p.id,p.expression FROM producers p JOIN reachable r ON r.id=p.id ORDER BY p.id'):
                    if not first:stream.write(',')
                    stream.write(json.dumps(['X'+str(offset+ident),expression]));first=False
                stream.write('],"outputs":'+json.dumps(outputs))
                if provenance['version']==2:
                    def typed_output(text):
                        node=restore(syntax(text))
                        def visit(value):
                            if isinstance(value,dict):
                                if value.get('kind')=='input' and value['name'] not in input_set:value['kind']='local'
                                for child in value.values():visit(child)
                            elif isinstance(value,list):
                                for child in value:visit(child)
                        visit(node);return node
                    stream.write(',"typedProgram":{"schemaVersion":1,"inputs":'+json.dumps(
                        inputs.descriptor() if isinstance(inputs,ScalarInputs) else [{'name':name,'dtype':'f64'} for name in inputs])+',"definitions":[')
                    first=True
                    for ident,expression in db.execute('SELECT p.id,p.structured FROM producers p JOIN reachable r ON r.id=p.id ORDER BY p.id'):
                        if not first:stream.write(',')
                        stream.write('{"name":'+json.dumps('X'+str(offset+ident))+',"expression":'+expression+'}');first=False
                    stream.write('],"outputs":'+json.dumps([typed_output(value) for value in outputs])+
                        ',"provenance":'+json.dumps(provenance)+',"finalArtifactAdmitted":false}')
                stream.write('}\n')
                stream.flush();os.fsync(stream.fileno())
            os.replace(temporary,destination)
        finally:
            if temporary is not None and temporary.exists():temporary.unlink()
        return {'producers':count,'outputs':len(outputs),'bytes':destination.stat().st_size,
                'compilerDescriptorOnly':True,'wholeModelAdmitted':False}
    finally:db.close()

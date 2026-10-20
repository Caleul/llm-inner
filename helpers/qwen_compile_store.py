"""Persistent build-time scalar composition with bounded SQLite page cache.

This database is compiler state, never an inference artifact. Every producer
is immutable and resolved from original embeddings or older producers. Resume
requires exact provenance; stage commits are atomic. Shared nodes preserve
numeric association, rounding and common decisions.
"""
import ast
import hashlib
import json
import sqlite3
import zlib
from pathlib import Path
from direct_sympy_scalar import ScalarProgram,dependencies
from direct_sympy_strings import syntax
from qwen_shared_cse import PURE_OPERATORS
from qwen_structural_compiler import StructuralCompiler, bridge, restore
from qwen_structural_inputs import ScalarInputs, decode


PASS_ENCODING=b'QWEN_PASS_Z1\0'


def encode_pass_event(event):
    text=json.dumps(event,separators=(',',':'))
    raw=text.encode()
    if len(raw)>=256:
        compressed=PASS_ENCODING+zlib.compress(raw,1)
        if len(compressed)<len(raw):return compressed
    return text


def decode_pass_event(value):
    if isinstance(value,bytes) and value.startswith(PASS_ENCODING):
        value=zlib.decompress(value[len(PASS_ENCODING):]).decode()
    return json.loads(value)


class CompileStore:
    def __init__(self,path,inputs,provenance):
        self.inputs=decode(inputs)
        self.compiler=StructuralCompiler(self.inputs,provenance=provenance)
        compiler_files=('qwen_compile_store.py','qwen_structural_compiler.py','qwen_structural_inputs.py','direct_sympy_strings.py',
            'direct_sympy_conditions.py','direct_sympy_signatures.py','direct_sympy_words.py')
        compiler_identity={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in compiler_files}
        signature=json.dumps({'version':2,'expressionFormat':'typed-json/certified-f64-envelope',
            'compilerIdentity':compiler_identity,
            'inputs':self.inputs.descriptor() if isinstance(self.inputs,ScalarInputs) else self.inputs,'provenance':provenance},sort_keys=True,separators=(',',':'))
        self.db=sqlite3.connect(path)
        self.db.execute('PRAGMA cache_size=-32768')
        self.db.execute('PRAGMA mmap_size=0')
        tables={row[0] for row in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        existing=self.db.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone() if 'metadata' in tables else None
        if existing and existing[0]!=signature:
            self.db.close();raise ValueError('Compiler-state provenance mismatch')
        if tables and not existing:
            self.db.close();raise ValueError('Existing state has no compatible provenance')
        self.db.executescript('''
CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS producers(id INTEGER PRIMARY KEY,expression TEXT UNIQUE NOT NULL,structured TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS stages(name TEXT PRIMARY KEY,signature TEXT NOT NULL,outputs TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS passes(id INTEGER PRIMARY KEY,event TEXT NOT NULL);
''')
        if not existing:
            self.db.execute("INSERT INTO metadata VALUES ('provenance',?)",(signature,));self.db.commit()
        maximum=self.db.execute('SELECT MAX(id) FROM producers').fetchone()[0] or 0
        self.serial=maximum+1
        self.input_set=self.inputs if isinstance(self.inputs,ScalarInputs) else set(self.inputs)
        # Global names use a disjoint interval even for non-contiguous interfaces.
        self.offset=self.inputs.maximum if isinstance(self.inputs,ScalarInputs) else max((int(name[1:]) for name in self.inputs),default=0)
    def pass_events(self):
        for value, in self.db.execute('SELECT event FROM passes ORDER BY id'):
            yield decode_pass_event(value)
    def close(self):self.db.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def resolved(self,name):
        if name in self.input_set:return True
        if not name.startswith('X') or not name[1:].isdigit():return False
        ident=int(name[1:])-self.offset
        return bool(self.db.execute('SELECT 1 FROM producers WHERE id=?',(ident,)).fetchone())
    def intern(self,node):
        canonical_candidate=ast.unparse(node)
        names=dependencies(canonical_candidate)
        # Existence observations live only through this admission's read-only
        # validation. A later admission or transaction never reuses them.
        resolution={}
        def resolved_once(name):
            if name not in resolution:resolution[name]=self.resolved(name)
            return resolution[name]
        for name in names:
            if not resolved_once(name):raise ValueError('Unresolved global producer '+name)
        functions={child.func for child in ast.walk(node) if isinstance(child,ast.Call)}
        for child in ast.walk(node):
            if isinstance(child,ast.Name) and child not in functions and not resolved_once(child.id):
                raise ValueError('External scalar data dependency '+child.id)
            if isinstance(child,ast.Call) and (not isinstance(child.func,ast.Name) or child.func.id not in PURE_OPERATORS):
                raise ValueError('Uncertified scalar operator')
        # A resolved name already denotes a completely defined producer.
        # Reusing an identical canonical expression reuses its prior fixed
        # point; it does not introduce a new algebraic rewrite or decision.
        # Validate dependencies and operator purity before consulting this
        # cache, so an unresolved producer can never be admitted by a hit.
        if not self.compiler.domains:
            if isinstance(node,ast.Name):
                return node.id
            previous=self.db.execute('SELECT id FROM producers WHERE expression=?',
                                     (canonical_candidate,)).fetchone()
            if previous:
                name='X'+str(self.offset+previous[0])
                self.db.execute('INSERT INTO passes(event) VALUES (?)',
                    (json.dumps({'pass':'reuse-identical-resolved-fixed-point',
                                 'producer':name,'numericAssociationUnchanged':True},
                                separators=(',',':')),))
                return name
        # Import once into authoritative JSON, then run the certified global
        # fixed point before admitting this producer or expanding another.
        expression=restore(node)
        original_inputs=self.compiler.inputs
        self.compiler.inputs=tuple(sorted(names,key=lambda name:int(name[1:])))
        self.compiler.serial=max(self.offset,max((int(name[1:]) for name in names),default=0))+1
        event_start=len(self.compiler.events)
        try:expression=self.compiler.compile(expression)
        finally:self.compiler.inputs=original_inputs
        text=ast.unparse(bridge(expression))
        def mark_locals(value):
            if isinstance(value,dict):
                if value.get('kind')=='input' and value['name'] not in self.input_set:
                    value['kind']='local'
                for child in value.values():mark_locals(child)
            elif isinstance(value,list):
                for child in value:mark_locals(child)
        mark_locals(expression)
        for event in self.compiler.events[event_start:]:
            self.db.execute('INSERT INTO passes(event) VALUES (?)',(encode_pass_event(event),))
        self.compiler.events.clear()
        self.compiler.cache.clear()
        self.compiler.cas.events.clear()
        self.compiler.cas.condition_events.clear()
        self.compiler.cas.word_factor_events.clear()
        if isinstance(node,ast.Name):return text
        existing=self.db.execute('SELECT id FROM producers WHERE expression=?',(text,)).fetchone()
        if existing:return 'X'+str(self.offset+existing[0])
        ident=self.serial;self.serial+=1
        self.db.execute('INSERT INTO producers VALUES (?,?,?)',(ident,text,json.dumps(expression,separators=(',',':'))))
        return 'X'+str(self.offset+ident)
    def append(self,name,program,bindings=None):
        program.validate()
        bindings=dict(zip(program.inputs,self.inputs)) if bindings is None else dict(bindings)
        if set(bindings)!=set(program.inputs):raise ValueError('Complete stage input bindings required')
        signature=hashlib.sha256(json.dumps({'inputs':program.inputs,'definitions':program.definitions,
            'outputs':program.outputs,'bindings':bindings},sort_keys=True).encode()).hexdigest()
        previous=self.db.execute('SELECT signature,outputs FROM stages WHERE name=?',(name,)).fetchone()
        if previous:
            if previous[0]!=signature:raise ValueError('Stage provenance changed')
            return tuple(json.loads(previous[1]))
        serial=self.serial
        try:
            self.db.execute('BEGIN IMMEDIATE')
            aliases={key:self.intern(syntax(value)) for key,value in bindings.items()}
            class Bind(ast.NodeTransformer):
                def visit_Name(_,node):
                    if node.id.startswith('X'):
                        if node.id not in aliases:raise ValueError('Unresolved stage producer '+node.id)
                        return ast.copy_location(ast.Name(id=aliases[node.id],ctx=ast.Load()),node)
                    return node
            transform=Bind()
            for local,text in program.definitions:
                # Simultaneous hygienic renaming is followed immediately by
                # exact canonical sharing, before any subsequent producer.
                aliases[local]=self.intern(transform.visit(syntax(text)))
            outputs=tuple(self.intern(transform.visit(syntax(text))) for text in program.outputs)
            self.db.execute('INSERT INTO stages VALUES (?,?,?)',(name,signature,json.dumps(outputs)))
            self.db.commit();return outputs
        except BaseException:
            self.db.rollback();self.serial=serial;raise
    def program(self,outputs):
        """Materialize a pruned closure for bounded candidates only.

        The database can contain other stages; unreachable rows are not exposed
        as runtime inputs or carried into the requested output's closure.
        """
        if isinstance(self.inputs,ScalarInputs):raise ValueError('Implicit input domain requires structural or streaming export')
        reachable=self._closure(outputs)
        definitions=tuple((name,ast.unparse(bridge(reachable[name]))) for name in sorted(reachable,key=lambda x:int(x[1:])))
        return ScalarProgram(self.inputs,definitions,tuple(outputs)).validate()

    def _closure(self,outputs):
        pending={name for output in outputs for name in dependencies(output) if name not in self.input_set}
        reachable={}
        while pending:
            name=pending.pop()
            if name in reachable:continue
            if not self.resolved(name):raise ValueError('Unresolved requested output')
            ident=int(name[1:])-self.offset
            structured=self.db.execute('SELECT structured FROM producers WHERE id=?',(ident,)).fetchone()[0]
            node=json.loads(structured)
            text=ast.unparse(bridge(node))
            reachable[name]=node
            pending.update(child for child in dependencies(text) if child not in self.input_set and child not in reachable)
        return reachable

    def structured_program(self,outputs):
        """Resolved typed closure; strings are a compatibility diagnostic only."""
        reachable=self._closure(outputs)
        definitions=[]
        for name in sorted(reachable,key=lambda name:int(name[1:])):
            definitions.append({'name':name,'expression':reachable[name]})
        def output(value):
            node=restore(syntax(value))
            def visit(child):
                if isinstance(child,dict):
                    if child.get('kind')=='input' and child['name'] not in self.input_set:child['kind']='local'
                    for item in child.values():visit(item)
                elif isinstance(child,list):
                    for item in child:visit(item)
            visit(node);return node
        return {'schemaVersion':1,'inputs':self.inputs.descriptor() if isinstance(self.inputs,ScalarInputs) else [{'name':name,'dtype':'f64'} for name in self.inputs],
            'definitions':definitions,'outputs':[output(value) for value in outputs],
            'provenance':json.loads(self.db.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0]),
            'passCount':self.db.execute('SELECT COUNT(*) FROM passes').fetchone()[0],
            'finalArtifactAdmitted':False}

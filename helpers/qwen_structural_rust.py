"""Emit resolved JSON arithmetic as joint and embedding-only independent Rust.

The emitter rejects pending numerical boundaries. Lowering/certification belongs
to the compiler, never to a fallback inference kernel or a runtime interpreter.
"""
import ast
import copy
from pathlib import Path

from direct_sympy_rust import RustExpression
from qwen_structural_compiler import bridge
from qwen_structural_inputs import ScalarInputs, decode


def names(value):
    if isinstance(value,dict):
        result={value['name']} if value.get('kind') in ('input','local') else set()
        for item in value.values():result.update(names(item))
        return result
    if isinstance(value,list):
        result=set()
        for item in value:result.update(names(item))
        return result
    return set()


def validate(document, *, allow_numeric=False):
    inputs=decode(document['inputs'])
    available={}
    def check(value, *, output=False):
        bridge(value)
        if output and value['dtype']!='f64':raise ValueError('Logit must be f64')
        pending=[value]
        while pending:
            item=pending.pop()
            if isinstance(item,dict):
                if item.get('kind')=='numeric' and not allow_numeric:raise ValueError('Unlowered numeric boundary: '+item['operator'])
                if item.get('kind')=='input' and item['name'] not in inputs:raise ValueError('External activation input')
                if item.get('kind')=='local' and item['name'] not in available:raise ValueError('Unresolved/future local')
                if item.get('kind') in ('input','local') and ('f64' if item['name'] in inputs else available.get(item['name']))!=item['dtype']:
                    raise ValueError('Binding dtype mismatch')
                pending.extend(item.values())
            elif isinstance(item,list):pending.extend(item)
    for definition in document['definitions']:
        if definition['name'] in available or definition['name'] in inputs:raise ValueError('Repeated producer')
        check(definition['expression']);available[definition['name']]=definition['expression']['dtype']
    for output in document['outputs']:check(output,output=True)
    if not document['outputs']:raise ValueError('All-logit output vector required')
    return document


class Expression(RustExpression):
    def __init__(self, inputs, locals):
        self.inputs=decode(inputs)
        super().__init__(len(self.inputs))
        self.bindings={} if isinstance(self.inputs,ScalarInputs) else {name:('f64',f'input[{index}]') for index,name in enumerate(self.inputs)}
        self.bindings.update({item['name']:(item['expression']['dtype'],'v'+item['name'][1:]) for item in locals})

    def emit(self,node,expected=None):
        if isinstance(node,ast.Name):
            if isinstance(self.inputs,ScalarInputs) and node.id in self.inputs:
                if expected not in (None,'f64'):raise ValueError('Unexpected original scalar type')
                return 'f64',f'input[{self.inputs.index(node.id)}]'
            if node.id not in self.bindings:raise ValueError('Unknown resolved scalar')
            kind,text=self.bindings[node.id]
            if expected not in (None,kind):raise ValueError('Unexpected scalar type')
            return kind,text
        return super().emit(node,expected)


def emit_lines(document):
    from qwen_structural_numeric import lower
    document=validate(lower(copy.deepcopy(document)))
    definitions=document['definitions'];outputs=document['outputs']
    emitter=Expression(document['inputs'],definitions)
    def body(selected):
        needed=set()
        for output in selected:needed.update(names(output))
        kept=[]
        for definition in reversed(definitions):
            if definition['name'] in needed:
                kept.append(definition);needed.update(names(definition['expression']))
        yield f'assert_eq!(input.len(),{len(emitter.inputs)});'
        for definition in reversed(kept):
            dtype=definition['expression']['dtype']
            yield 'let v'+definition['name'][1:]+':'+dtype+'='+emitter.emit(bridge(definition['expression']),dtype)[1]+';'
    yield f'pub fn predict_all(input:&[f64])->[f64;{len(outputs)}]{{'
    yield from body(outputs)
    yield '['+','.join(emitter.emit(bridge(value),'f64')[1] for value in outputs)+']}'
    for coordinate,output in enumerate(outputs):
        yield f'pub fn logit_{coordinate}(input:&[f64])->f64{{'
        yield from body([output])
        yield emitter.emit(bridge(output),'f64')[1]+'}'


def emit(document):
    return '\n'.join(emit_lines(document))+'\n'


def write(path,document):
    lines=iter(emit_lines(document))
    first=next(lines)  # Complete numerical admission precedes file creation.
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as stream:
        stream.write(first+'\n')
        for line in lines:stream.write(line+'\n')
    temporary.replace(path)
    return {'bytes':path.stat().st_size,'independentFunctions':len(document['outputs']),
        'scope':'Resolved JSON emission; executable parity required','finalArtifactAdmitted':False}

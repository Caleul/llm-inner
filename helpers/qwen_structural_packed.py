"""Substitute the certified packed QMV product into elementary typed JSON.

The packed division's flush threshold survives the rewrite. The resulting
ordered F32 multiply is lowered by the arithmetic pass. Fused packed
accumulation remains a distinct boundary until fused rounding is closed.
"""
import copy

from qwen_structural_bf16 import word, operation, compare, choose, arithmetic, ieee_word
from qwen_structural_compiler import StructuralCompiler, literal, literal_value
from qwen_structural_inputs import decode


def lower_document(document):
    result=copy.deepcopy(document)
    compiler=StructuralCompiler(decode(result['inputs']))
    available=set()
    converted=0
    def visit(value):
        nonlocal converted
        if not isinstance(value,dict):return value
        if value.get('kind')=='numeric' and value['operator']=='MetalPackedProduct':
            source,divisor,coefficient=value['args']
            if divisor.get('kind')!='literal' or coefficient.get('kind')!='literal':
                raise ValueError('Fixed packed-product constants required')
            d,q=literal_value(divisor),literal_value(coefficient)
            if d not in (16,256,4096) or q not in range(16):raise ValueError('Uncertified packed-product geometry')
            source={'kind':'numeric','dtype':'f64','operator':'R32','args':[visit(source)]}
            raw=operation('Bits64',source)
            magnitude=operation('U64And',raw,word(0x7fffffffffffffff))
            sign=operation('Float64',operation('U64And',raw,word(0x8000000000000000)))
            product={'kind':'numeric','dtype':'f64','operator':'R32',
                'args':[arithmetic('mul',source,literal(q))]}
            answer=compiler.stabilize(choose(compare('lt',magnitude,word(ieee_word(d*2.0**-126))),sign,product))
            def mark(node):
                if isinstance(node,dict):
                    if node.get('kind')=='input' and node['name'] in available:node['kind']='local'
                    for child in node.values():mark(child)
                elif isinstance(node,list):
                    for child in node:mark(child)
            mark(answer);converted+=1;return answer
        return {key:([visit(item) for item in child] if isinstance(child,list) else visit(child))
            for key,child in value.items()}
    for definition in result['definitions']:
        definition['expression']=visit(definition['expression']);available.add(definition['name'])
    result['outputs']=[visit(value) for value in result['outputs']]
    result['packedProductLowering']={'converted':converted,'fusedAccumulationLowered':False,'passes':compiler.events}
    result['finalArtifactAdmitted']=False
    return result

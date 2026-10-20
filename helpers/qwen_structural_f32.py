"""Elementary JSON lowering of Metal's explicit F64 -> F32 conversion.

Add/subtract/multiply first convert and flush both operands, then preserve
their ordered operation and final RN-even/FTZ boundary. F32 products have at
most 48 significant bits, so F64 represents them exactly. For addition,
operands near an F32 rounding midpoint fit F64 exactly; operands farther
apart cannot move a representable F32 result across a rounding midpoint.
Division and fused operations require separate lowering and remain pending.
"""
import copy
import struct

from qwen_structural_bf16 import word, operation, compare, choose, ieee_word, arithmetic
from qwen_structural_compiler import StructuralCompiler, fingerprint, literal_value, bridge, literal
from qwen_structural_inputs import ScalarInputs, decode, number


def lower_conversion(source):
    if source['dtype']!='f64':raise ValueError('Certified F64 envelope required')
    raw=operation('Bits64',source)
    magnitude=operation('U64And',raw,word(0x7fffffffffffffff))
    sign=operation('U64And',raw,word(0x8000000000000000))
    odd=operation('U64And',operation('U64Shr',magnitude,word(29)),word(1))
    rounded=operation('U64And',operation('U64Add',magnitude,
        operation('U64Add',word((1<<28)-1),odd)),word(((1<<64)-1)^((1<<29)-1)))
    minimum=ieee_word(2.0**-126)
    # The highest F32 subnormal has odd significand. Its midpoint with
    # minimum normal rounds to minimum normal, then survives Metal FTZ.
    frontier=ieee_word(2.0**-126-2.0**-150)
    small=choose(compare('lt',magnitude,word(frontier)),word(0),word(minimum))
    finite=choose(compare('lt',magnitude,word(minimum)),small,
        choose(compare('lt',magnitude,word(ieee_word(2.0**128-2.0**103))),
            rounded,word(0x7ff0000000000000)))
    result=operation('Float64',operation('U64Or',finite,sign))
    return choose(compare('gt',magnitude,word(0x7ff0000000000000)),
        operation('Float64',word(0x7ff8000000000000)),result)


def lower_document(document):
    result=copy.deepcopy(document)
    inputs=decode(result['inputs'])
    compiler=StructuralCompiler(inputs)
    locals_available=set()
    converted=0
    retained=0
    lowered_arithmetic=0
    redundant=0
    normal_names=set()
    original_definitions=result['definitions']
    maximum=inputs.maximum if isinstance(inputs,ScalarInputs) else max(map(number,inputs),default=0)
    serial=max(maximum,max((number(item['name']) for item in original_definitions),default=0))+1
    result['definitions']=[]
    shared={}
    def normal_f32(value):
        if value.get('kind') in ('input','local'):return value['name'] in normal_names
        if value.get('kind')=='numeric':
            if value['operator'] in ('R32','FMA32','MetalPackedProduct','MetalPackedAccumulate'):return True
            if value['operator']=='RBF16':return normal_f32(value['args'][0])
        if value.get('kind')=='literal' and value.get('dtype')=='f64':
            number=literal_value(value)
            try:return struct.unpack('>f',struct.pack('>f',number))[0]==number and (number==0 or abs(number)>=2.0**-126)
            except OverflowError:return False
        if value.get('kind')=='branch':return all(normal_f32(arm['value']) for arm in value['arms'])
        if value.get('kind')=='word' and value['operator']=='Float64':
            source=value['args'][0]
            if source.get('kind')=='word' and source['operator']=='U64And':
                return any(arg.get('kind')=='literal' and arg.get('dtype')=='u64' and arg['value']==0x8000000000000000 for arg in source['args'])
        return False
    def stabilize(value,facts=()):
        answer=compiler.stabilize(value,facts)
        def mark(child):
            if isinstance(child,dict):
                if child.get('kind')=='input' and child['name'] in locals_available:child['kind']='local'
                for item in child.values():mark(item)
            elif isinstance(child,list):
                for item in child:mark(item)
        mark(answer);return answer
    def bind(value,conditional,facts):
        nonlocal serial
        value=stabilize(value,facts)
        if conditional or value['kind'] in ('input','local','literal'):return value
        key=fingerprint(value)
        if key in shared:return copy.deepcopy(shared[key])
        name='X'+str(serial);serial+=1
        result['definitions'].append({'name':name,'expression':value})
        locals_available.add(name)
        reference={'kind':'local','dtype':value['dtype'],'name':name}
        shared[key]=reference
        return copy.deepcopy(reference)
    def visit(value,conditional=False,facts=()):
        nonlocal converted,retained,lowered_arithmetic,redundant
        if not isinstance(value,dict):return value
        if value.get('kind')=='branch':
            arms=[];remaining=facts
            for arm in value['arms']:
                condition=visit(arm['condition'],True,remaining)
                tree=bridge(condition)
                truth=compiler.cas.branch_facts.truth(tree,remaining)
                own=compiler.cas.branch_facts.assume(tree,True,remaining)
                if truth is not False and own is not None:
                    arms.append({'condition':literal(True) if truth is True else condition,
                        'value':visit(arm['value'],True,own)})
                remaining=compiler.cas.branch_facts.assume(tree,False,remaining)
                if remaining is None:break
            if not arms:raise ValueError('No valid numerical lowering branch')
            if len(arms)==1 and arms[0]['condition']==literal(True):return arms[0]['value']
            return dict(value,arms=arms)
        if value.get('kind')=='numeric' and value['operator']=='R32':
            source=value['args'][0]
            if source.get('kind')=='binary':
                operator=source['operator']
                if operator not in ('add','sub','mul'):retained+=1
                else:
                    operands=[bind(visit(arg,conditional,facts) if normal_f32(arg) else lower_conversion(visit(arg,conditional,facts)),conditional,facts) for arg in source['args']]
                    # These local producers contain their full input closure.
                    # Never hoist a producer out of its original branch arm.
                    exact=bind(arithmetic(operator,*operands),conditional,facts)
                    answer=stabilize(lower_conversion(exact),facts)
                    converted+=1;lowered_arithmetic+=1
                    return answer
            else:
                if normal_f32(source):
                    redundant+=1
                    compiler.events.append({'pass':'redundant-metal-f32-conversion',
                        'source':fingerprint(source),'certificate':'Normal F32, signed zero, infinity or canonical NaN'})
                    return visit(source,conditional,facts)
                answer=stabilize(lower_conversion(visit(source,conditional,facts)),facts)
                converted+=1;return answer
        return {key:([visit(item,conditional,facts) for item in child] if isinstance(child,list) else visit(child,conditional,facts))
            for key,child in value.items()}
    for definition in original_definitions:
        normal=normal_f32(definition['expression'])
        definition['expression']=visit(definition['expression'])
        result['definitions'].append(definition)
        locals_available.add(definition['name'])
        if normal:normal_names.add(definition['name'])
    result['outputs']=[visit(value) for value in result['outputs']]
    result['f32ConversionLowering']={'converted':converted,'arithmeticBoundariesRetained':retained,
        'orderedArithmeticLowered':lowered_arithmetic,
        'redundantConversionsEliminated':redundant,
        'rounding':'RN-even then Metal FTZ and canonical NaN','passes':compiler.events}
    result['finalArtifactAdmitted']=False
    return result

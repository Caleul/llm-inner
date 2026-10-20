"""Lower BF16 conversion of proved F32 values into typed elementary JSON.

This is the checkpoint's RN-even conversion, including BF16 subnormals,
signed zero, overflow and canonical NaN. It does not flush BF16 subnormals.
F64 to F32 conversion is a distinct boundary: applying this template to an
arbitrary F64 expression would remove double rounding and is forbidden.
"""
import copy
import struct

from qwen_structural_compiler import StructuralCompiler, bridge, literal
from qwen_structural_inputs import decode


def word(value):
    return {'kind':'literal','dtype':'u64','value':value}


def operation(name,*args):
    dtype='f64' if name=='Float64' else 'u64'
    return {'kind':'word','dtype':dtype,'operator':name,'args':list(args)}


def arithmetic(name,left,right):
    return {'kind':'binary','dtype':'f64','operator':name,'args':[left,right]}


def compare(name,left,right):
    return {'kind':'compare','dtype':'bool','operator':name,'args':[left,right]}


def choose(condition,yes,no):
    return {'kind':'branch','dtype':yes['dtype'],'arms':[
        {'condition':condition,'value':yes},{'condition':literal(True),'value':no}]}


def ieee_word(value):
    return struct.unpack('>Q',struct.pack('>d',value))[0]


def lower(source, *, f32_proved=False):
    if not f32_proved:raise ValueError('BF16 lowering requires a proved F32 source')
    if source['dtype']!='f64':raise ValueError('F32 value must use the certified F64 envelope')
    raw=operation('Bits64',source)
    magnitude=operation('U64And',raw,word(0x7fffffffffffffff))
    sign=operation('U64And',raw,word(0x8000000000000000))
    # F32 -> BF16 drops sixteen F32 bits, i.e. 45 bits in the F64 envelope.
    odd=operation('U64And',operation('U64Shr',magnitude,word(45)),word(1))
    normal=operation('U64And',operation('U64Add',magnitude,
        operation('U64Add',word((1<<44)-1),odd)),word(((1<<64)-1)^((1<<45)-1)))
    positive=operation('Float64',magnitude)
    offset=literal(2.0**-81)
    subnormal=operation('Bits64',arithmetic('sub',arithmetic('add',positive,offset),offset))
    overflow=ieee_word(2.0**128-2.0**119)
    finite=choose(compare('lt',magnitude,word(ieee_word(2.0**-126))),subnormal,
        choose(compare('lt',magnitude,word(overflow)),normal,word(0x7ff0000000000000)))
    rounded=operation('Float64',operation('U64Or',finite,sign))
    result=choose(compare('gt',magnitude,word(0x7ff0000000000000)),
        operation('Float64',word(0x7ff8000000000000)),rounded)
    bridge(result)
    return result


def lower_document(document, *, f32_inputs=()):
    """Use source dtype proofs; leave all other numerical boundaries pending.

    Proofs describe actual original inputs, not a requested simplification.
    Producers inherit F32-valuedness only from explicit numeric boundaries.
    Unproved conversions fail instead of changing their source operation.
    """
    result=copy.deepcopy(document)
    original=decode(result['inputs'])
    proven=set(f32_inputs)
    if any(name not in original for name in proven):raise ValueError('External F32 input certificate')
    count=0
    compiler=StructuralCompiler(original)
    locals_available=set()
    f32_boundaries={'Max32','FastExp2_32','MMA8BF16','MMA8F32BF16','Dot4F32','MMA8F32','R32','FMA32','MetalPackedProduct','MetalPackedAccumulate',
        'RBF16','SiluBF16','SigmoidBF16','SoftplusBF16','Exp32','FastExp32','RMSRSqrt32','RMSRoot32'}
    def is_f32(value):
        if value.get('kind') in ('input','local'):return value['name'] in proven
        if value.get('kind')=='numeric':return value['operator'] in f32_boundaries
        if value.get('kind')=='branch':return all(is_f32(arm['value']) for arm in value['arms'])
        if value.get('kind')=='literal' and value.get('dtype')=='f64':
            number=struct.unpack('>d',bytes.fromhex(value['bits']))[0]
            try:return struct.unpack('>f',struct.pack('>f',number))[0]==number
            except OverflowError:return False
        return False
    def visit(value):
        nonlocal count
        if not isinstance(value,dict):return value
        if value.get('kind')=='numeric' and value['operator']=='RBF16':
            source=value['args'][0]
            source_proof=is_f32(source)
            source=visit(source)
            replacement=lower(source,f32_proved=source_proof)
            replacement=compiler.stabilize(replacement)
            def restore_locals(value):
                if isinstance(value,dict):
                    if value.get('kind')=='input' and value['name'] in locals_available:
                        value['kind']='local'
                    for child in value.values():restore_locals(child)
                elif isinstance(value,list):
                    for child in value:restore_locals(child)
            restore_locals(replacement)
            count+=1
            return replacement
        answer={key:([visit(item) for item in child] if isinstance(child,list) else visit(child))
            for key,child in value.items()}
        return answer
    for definition in result['definitions']:
        proof=is_f32(definition['expression'])
        definition['expression']=visit(definition['expression'])
        if proof:proven.add(definition['name'])
        locals_available.add(definition['name'])
    result['outputs']=[visit(value) for value in result['outputs']]
    result['bf16Lowering']={'converted':count,'f32InputCertificates':sorted(f32_inputs),
        'rounding':'RN-even after original F32 boundary','flushBf16Subnormals':False,
        'passes':compiler.events}
    result['finalArtifactAdmitted']=False
    return result

"""Stream independent scalar output functions with compile-time dependency closure.

No runtime graph or cross-output activation arguments are emitted. This is an
emission primitive; a component descriptor is never whole-model certification.
"""
from direct_sympy_scalar import ScalarProgram, dependencies
from collections import OrderedDict
from qwen_metal_scalar_expression import MetalQMVExpression, METAL_QMV_MATH
from qwen_metal_scalar_expression import branchless_rounding_source
from qwen_scalar_rust import rms_inverse_root_body, rms_root_body
from qwen_silu_scalar import silu_body
from qwen_softplus_scalar import softplus_body
from direct_sympy_strings import syntax
from qwen_inline_math import MathInliner
import os
import tempfile
import hashlib


def write_closed_outputs(path, program, *, inline_math=True, expression_cache_bytes=16*1024**2,
                         incorporate_math=False, fragment_math=False, joint_outputs=False,
                         branchless_rounding=False, fixed_local_storage=False):
    program.validate()
    if expression_cache_bytes<0:raise ValueError('Negative expression cache budget')
    names={name for name,_ in program.definitions}
    edges={name:dependencies(text)&names for name,text in program.definitions}
    emitter=MetalQMVExpression(program.inputs,[name for name,_ in program.definitions])
    for name,text in program.definitions:
        if emitter.normal_f32(syntax(text)):emitter.normal_f32_names.add(name)
    arithmetic=branchless_rounding_source() if branchless_rounding else METAL_QMV_MATH
    math_source=arithmetic+rms_inverse_root_body()+rms_root_body()+silu_body()+softplus_body()
    inliner=MathInliner(math_source) if incorporate_math else None
    cache=OrderedDict();cache_size=0;hits=0;misses=0;peak_cache_size=0
    def emit(text):
        nonlocal cache_size,hits,misses,peak_cache_size
        if text in cache:
            hits+=1;value,size=cache.pop(text);cache[text]=(value,size);return value
        misses+=1;value=emitter.emit(syntax(text),'f64')[1]
        if inliner is not None:value=inliner.expression(value)
        # Count both expression and rendered UTF-8; cache never grows unbounded.
        size=len(text.encode())+len(value.encode())
        if size<=expression_cache_bytes:
            while cache and cache_size+size>expression_cache_bytes:
                _,(_,old_size)=cache.popitem(last=False);cache_size-=old_size
            cache[text]=(value,size);cache_size+=size;peak_cache_size=max(peak_cache_size,cache_size)
        return value
    counts=[]
    path.parent.mkdir(parents=True,exist_ok=True)
    fragment_directory=None
    fragment_count=0;fragment_bytes=0
    if fragment_math:
        fragment_directory=path.parent / (path.name+'.expressions')
        fragment_directory.mkdir(exist_ok=True)
    def rendered(text):
        nonlocal fragment_count,fragment_bytes
        value=emit(text).replace(';',';\n')
        if fragment_directory is None:return value
        payload=value.encode()
        name=hashlib.sha256(payload).hexdigest()+'.rs'
        fragment=fragment_directory/name
        if not fragment.exists():
            fd,temporary=tempfile.mkstemp(prefix=name+'.',dir=fragment_directory)
            with os.fdopen(fd,'wb') as stream:stream.write(payload)
            os.replace(temporary,fragment)
            fragment_count+=1;fragment_bytes+=len(payload)
        elif fragment.read_bytes()!=payload:
            raise ValueError('Expression content hash mismatch')
        return 'include!("'+fragment_directory.name+'/'+name+'")'
    fd,temporary=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
      with os.fdopen(fd,'w') as out:
        math=METAL_QMV_MATH if inline_math else METAL_QMV_MATH.replace('#[inline(always)]','#[inline(never)]')
        out.write('#![allow(unused_parens,unused_variables,unused_labels)]\n')
        if not incorporate_math:out.write(math+rms_inverse_root_body()+rms_root_body()+'\n')
        groups=[tuple(program.outputs)] if joint_outputs else [(output,) for output in program.outputs]
        for index, outputs in enumerate(groups):
            pending=set().union(*(dependencies(output)&names for output in outputs));reachable=set()
            while pending:
                name=pending.pop()
                if name in reachable:continue
                reachable.add(name);pending.update(edges[name]-reachable)
            closed_definitions=tuple((name,text) for name,text in program.definitions if name in reachable)
            slots={name:i for i,(name,_) in enumerate(closed_definitions)}
            if fixed_local_storage:
                cache.clear();cache_size=0
                emitter.bindings.update({name:f'unsafe {{ slots[{index}].assume_init() }}' for name,index in slots.items()})
            if joint_outputs:out.write(f'pub fn predict_all_logits(input:&[f64])->[f64;{len(outputs)}] {{\n')
            else:out.write(f'pub fn predict_logit{index}(input:&[f64])->f64 {{\n')
            if fixed_local_storage:out.write(f'let mut slots = [std::mem::MaybeUninit::<f64>::uninit();{len(slots)}];\n')
            for name,text in closed_definitions:
                if fixed_local_storage:out.write(f'slots[{slots[name]}]=std::mem::MaybeUninit::new('+rendered(text)+');\n')
                else:out.write('let v'+name[1:]+':f64='+rendered(text)+';\n')
            if joint_outputs:out.write('['+','.join(rendered(output) for output in outputs)+']\n}\n')
            else:out.write(rendered(outputs[0])+'\n}\n')
            counts.append(len(reachable))
      os.replace(temporary,path)
    except BaseException:
      os.unlink(temporary)
      raise
    return {'outputFunctions':len(counts),'localProducersPerOutput':counts,
            'inputOnlyFunctions':True,'crossOutputActivationArguments':False,
            'runtimeGraph':False,'fixedLocalStorage':fixed_local_storage,'jointOutputs':joint_outputs,
            'wordMaskRoundingSelection':branchless_rounding,
            'mathematicalHelpersIncorporated':incorporate_math,
            'compileTimeExpressionFragments':fragment_math,
            'newExpressionFragments':fragment_count,'newExpressionFragmentBytes':fragment_bytes,
            'compileTimeExpressionCacheBudgetBytes':expression_cache_bytes,
            'compileTimeExpressionCachePeakTextBytes':peak_cache_size,'compileTimeExpressionCacheHits':hits,'compileTimeExpressionCacheMisses':misses,'finalArtifactAdmitted':False}

"""Compile the MLX 0.32.3 scalar-output categorical Gumbel-max route."""
def emit(vocabulary):
    if vocabulary != 248320:raise ValueError('Pinned Qwen vocabulary required')
    lines=['#include <metal_stdlib>','using namespace metal;']
    for name,expression in [('negative_log','-metal::precise::log(input[i])'),('add',f'input[i]+input[i+{vocabulary}u]')]:
        lines.append(f'kernel void frozen_gumbel_{name}(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint lane [[thread_position_in_threadgroup]]){{')
        for start in range(0,vocabulary,1024):lines.append(f'{{uint i={start}u+lane;if(i<{vocabulary}u)output[i]={expression};}}')
        lines.append('}')
    lines += ['struct Pair{uint index;float value;};',
      'Pair best(Pair a,Pair b){return ((isnan(b.value)&&(!isnan(a.value)||a.index>b.index))||(!isnan(a.value)&&(a.value<b.value||(a.value==b.value&&a.index>b.index))))?b:a;}',
      'kernel void frozen_gumbel_argmax(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint lane [[thread_position_in_threadgroup]],uint s [[thread_index_in_simdgroup]],uint g [[simdgroup_index_in_threadgroup]]){',
      'threadgroup Pair groups[32];Pair current={0u,-INFINITY};']
    for start in range(0,vocabulary,1024):lines.append(f'{{uint i={start}u+lane;if(i<{vocabulary}u)current=best(current,Pair{{i,input[i]}});}}')
    for shift in (16,8,4,2,1):lines.append(f'current=best(current,Pair{{simd_shuffle_down(current.index,{shift}),simd_shuffle_down(current.value,{shift})}});')
    lines += ['if(s==0u)groups[g]=current;threadgroup_barrier(mem_flags::mem_threadgroup);',
      'current=groups[s];']
    for shift in (16,8,4,2,1):lines.append(f'current=best(current,Pair{{simd_shuffle_down(current.index,{shift}),simd_shuffle_down(current.value,{shift})}});')
    lines += ['if(lane==0u)output[0]=as_type<float>(current.index);','}']
    return '\n'.join(lines)+'\n'

def write(vocabulary,directory):
    import hashlib,json
    from pathlib import Path
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    source=emit(vocabulary);path=directory/'sampling-categorical.metal';path.write_text(source)
    entries=[{'name':'frozen_gumbel_'+name,'threadsPerThreadgroup':1024,'outputScalars':1 if name=='argmax' else vocabulary} for name in ('negative_log','add','argmax')]
    report={'vocabulary':vocabulary,'source':str(path.resolve()),'sourceSha256':hashlib.sha256(source.encode()).hexdigest(),'entries':entries,'categoricalRoute':'scalar-output-gumbel-max','referenceVersion':'mlx-0.32.3','categoricalImplemented':'source-only','nativeLibraryCompiled':False,'samplingCompiled':False,'wholeModelParity':False}
    (directory/'sampling-categorical-report.json').write_text(json.dumps(report,indent=2)+'\n');return report

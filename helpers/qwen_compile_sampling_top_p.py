"""Fixed top-p native math for the frozen complete-chat sampler.

Sort happens in the owning call; kernels contain fixed vocabulary and top-p.
Source emission is not full sampler or whole-model numerical admission.
"""
import struct

def emit(vocabulary,top_p):
    if type(vocabulary) is not int or vocabulary<=8192 or top_p!=.95:
        raise ValueError('Pinned complete vocabulary and authorized top-p required')
    bits=struct.unpack('<I',struct.pack('<f',top_p))[0]
    lines=['#include <metal_stdlib>','using namespace metal;',
      'kernel void frozen_top_p_exp(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint lane [[thread_position_in_threadgroup]]){']
    for start in range(0,vocabulary,1024):
        lines.append(f'{{uint i={start}u+lane;if(i<{vocabulary}u)output[i]=metal::precise::exp(input[i]);}}')
    lines += ['}', 'kernel void frozen_top_p_mass(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint lane [[thread_position_in_threadgroup]],uint s [[thread_index_in_simdgroup]],uint g [[simdgroup_index_in_threadgroup]]){',
      'threadgroup float groups[32];float prefix=0.0f;']
    for start in range(0,vocabulary,4096):
        lines+=['{',f'uint offset={start}u+lane*4u;']
        for i in range(4):lines.append(f'float a{i}=offset+{i}u<{vocabulary}u?input[{vocabulary-1}u-offset-{i}u]:0.0f;')
        lines+=['a1=a1+a0;a2=a2+a1;a3=a3+a2;',
          'float preceding=simd_prefix_exclusive_sum(a3);',
          'threadgroup_barrier(mem_flags::mem_threadgroup);if(s==31u)groups[g]=preceding+a3;',
          'threadgroup_barrier(mem_flags::mem_threadgroup);',
          'if(g==0u){float group_prefix=simd_prefix_exclusive_sum(groups[s]);groups[s]=group_prefix;}',
          'threadgroup_barrier(mem_flags::mem_threadgroup);']
        for i in range(4):lines.append(f'a{i}=a{i}+prefix;a{i}=a{i}+groups[g];a{i}=a{i}+preceding;')
        if start==0:lines.append(f'if(lane==0u)output[{vocabulary-1}]=0.0f;')
        for i in range(4):lines.append(f'if(offset+{i+1}u<{vocabulary}u)output[{vocabulary-2}u-offset-{i}u]=a{i};')
        lines+=['threadgroup_barrier(mem_flags::mem_threadgroup);',
          'if(g==31u&&s==31u)groups[0]=a3;',
          'threadgroup_barrier(mem_flags::mem_threadgroup);prefix=groups[0];','}']
    lines += ['}',
      'kernel void frozen_top_p_mask(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint lane [[thread_position_in_threadgroup]],uint s [[thread_index_in_simdgroup]],uint g [[simdgroup_index_in_threadgroup]]){',
      'threadgroup uint groups[32];threadgroup float threshold;',
      f'float total=input[{3*vocabulary}]+input[{2*vocabulary}];',
      f'float cut=as_type<float>(0x{bits:08x}u)*total;uint count=0;']
    for start in range(0,vocabulary,1024):
        lines.append(f'{{uint i={start}u+lane;if(i<{vocabulary}u)count+=uint(input[{3*vocabulary}u+i]>=cut);}}')
    lines+=['count=simd_sum(count);if(s==0u)groups[g]=count;threadgroup_barrier(mem_flags::mem_threadgroup);',
      'count=simd_sum(groups[s]);',
      f'if(lane==0u)threshold=count<{vocabulary}u?input[{vocabulary}u+count]:0.0f;',
      'threadgroup_barrier(mem_flags::mem_threadgroup);']
    for start in range(0,vocabulary,1024):
        lines.append(f'{{uint i={start}u+lane;if(i<{vocabulary}u)output[i]=input[i]<threshold?-INFINITY:input[i];}}')
    lines.append('}')
    return '\n'.join(lines)+'\n'

def write(vocabulary,top_p,directory):
    import hashlib,json
    from pathlib import Path
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    source=emit(vocabulary,top_p);path=directory/'sampling-top-p.metal';path.write_text(source)
    report={'vocabulary':vocabulary,'topP':top_p,'source':str(path.resolve()),
      'sourceSha256':hashlib.sha256(source.encode()).hexdigest(),
      'entries':[{'name':name,'threadsPerThreadgroup':1024,'outputScalars':vocabulary}
                 for name in ('frozen_top_p_exp','frozen_top_p_mass','frozen_top_p_mask')],
      'integerCountBound':vocabulary,'nativeLibraryCompiled':False,'samplingCompiled':False,'wholeModelParity':False}
    (directory/'sampling-top-p-report.json').write_text(json.dumps(report,indent=2)+'\n');return report

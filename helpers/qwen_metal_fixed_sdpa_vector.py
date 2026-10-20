"""Fixed small-context SDPA preserving native SIMD32 vector reduction order.

The numerical structure follows MLX v0.32.3 sdpa_vector.h. All sequence
iterations and causal choices are bound at emission, not runtime length.
"""


def source(positions):
    if type(positions) is not int or not 1<=positions<=5:raise ValueError('Fixed GQA6 vector geometry1..5 required; parity separate')
    n=positions
    mask=','.join('true' if key<=query else 'false' for query in range(n) for key in range(32))
    lines=['#include <metal_stdlib>','using namespace metal;',f'constant bool use_key[{n*32}]={{{mask}}};',
      'kernel void qwen_fixed_sdpa_vector(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint group [[threadgroup_position_in_grid]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){',
      f'uint head=group/{n}u;uint query=group%{n}u;uint kvhead=head/6u;',
      'threadgroup float outputs[1024];threadgroup float maxima[32];threadgroup float sums[32];',
      'float maximum=-FLT_MAX;float sum=0.0f;']
    for j in range(8):lines.append(f'float q{j}=0.0625f*input[query*8192u+head*256u+lane*8u+{j}u];float o{j}=0.0f;')
    lines.append(f'if(use_key[query*32u+sg]){{float score=0.0f;')
    for j in range(8):lines.append(f'score+=q{j}*input[sg*8192u+6144u+kvhead*256u+lane*8u+{j}u];')
    lines+=['score=simd_sum(score);float updated=max(maximum,score);float factor=fast::exp(maximum-updated);float weight=fast::exp(score-updated);maximum=updated;sum=sum*factor+weight;']
    for j in range(8):lines.append(f'o{j}=o{j}*factor+weight*input[sg*8192u+7168u+kvhead*256u+lane*8u+{j}u];')
    lines+=['}','if(lane==0u){maxima[sg]=maximum;sums[sg]=sum;}threadgroup_barrier(mem_flags::mem_threadgroup);',
      'maximum=maxima[lane];float updated=simd_max(maximum);float factor=fast::exp(maximum-updated);sum=simd_sum(sums[lane]*factor);']
    for j in range(8):
        lines+=[f'outputs[lane*32u+sg]=o{j};threadgroup_barrier(mem_flags::mem_threadgroup);',f'o{j}=simd_sum(outputs[sg*32u+lane]*factor);o{j}=sum==0.0f?o{j}:o{j}/sum;threadgroup_barrier(mem_flags::mem_threadgroup);']
    lines.append('if(lane==0u){')
    for j in range(8):
        lines+=[f'uint w{j}=as_type<uint>(o{j});',f'w{j}=((w{j}&0x7fffffffu)>0x7f800000u)?0x7fc00000u:w{j};',f'output[query*6144u+head*256u+sg*8u+{j}u]=as_type<float>((w{j}+32767u+((w{j}>>16)&1u))&0xffff0000u);']
    return '\n'.join(lines+['}','}'])+'\n'

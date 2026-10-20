"""Fixed BF16 dense probability/value multiplication; numerical admission separate."""

def source(positions):
    if type(positions) is not int or not 1<=positions<=32:
        raise ValueError('Fixed M32/K16 candidate geometry1..32 required; numerical admission separate')
    n=positions;p=24*n*n
    lines=['#include <metal_stdlib>','using namespace metal;',
      'kernel void qwen_fixed_attention_values(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint3 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]]){',
      'uint head=group.y;uint col=group.x*32u;uint tm=(sg/2u)*8u;uint tn=(sg%2u)*8u;',
      'threadgroup float a[640],b[640],y[1024];',
      'simdgroup_float8x8 c00(0.0f),c01(0.0f),c10(0.0f),c11(0.0f);']
    if n<=16:
        for i in range(4):
            lines += ['{',f'uint flat=tid+{i*128}u;uint r=flat/16u;uint k=flat%16u;',
              f'a[r*20u+k]=(r<{n}u&&k<{n}u)?input[head*{n*n}u+r*{n}u+k]:0.0f;',
              f'b[r*20u+k]=k<{n}u?input[{p}u+k*8192u+7168u+(head/6u)*256u+col+r]:0.0f;','}']
        lines.append('threadgroup_barrier(mem_flags::mem_threadgroup);')
        for kk in (0,8):
            lines+=['{','simdgroup_float8x8 a0,a1,b0,b1;',f'simdgroup_load(a0,a+tm*20u+{kk}u,20);',f'simdgroup_load(a1,a+(tm+16u)*20u+{kk}u,20);',f'simdgroup_load(b0,b+tn*20u+{kk}u,20,ulong2(0),true);',f'simdgroup_load(b1,b+(tn+16u)*20u+{kk}u,20,ulong2(0),true);','simdgroup_multiply_accumulate(c00,a0,b0,c00);','simdgroup_multiply_accumulate(c01,a0,b1,c01);','simdgroup_multiply_accumulate(c10,a1,b0,c10);','simdgroup_multiply_accumulate(c11,a1,b1,c11);','}']
    else:
        lines.append('uint lane=tid%32u;uint qid=lane/4u;uint sm=(qid&4u)+((lane/2u)%4u);uint sn=(qid&2u)*2u+(lane%2u)*2u;')
        for base in range(0,n,16):
            for i in range(4):
                lines += ['{',f'uint flat=tid+{i*128}u;uint r=flat/16u;uint k=flat%16u;',
                  f'a[r*20u+k]=(r<{n}u&&k+{base}u<{n}u)?input[head*{n*n}u+r*{n}u+k+{base}u]:0.0f;',
                  f'b[r*20u+k]=k+{base}u<{n}u?input[{p}u+(k+{base}u)*8192u+7168u+(head/6u)*256u+col+r]:0.0f;','}']
            lines.append('threadgroup_barrier(mem_flags::mem_threadgroup);')
            for kk in (0,8):
                lines+=['{','simdgroup_float8x8 a0,a1,b0,b1;',f'simdgroup_load(a0,a+tm*20u+{kk}u,20);',f'simdgroup_load(a1,a+(tm+16u)*20u+{kk}u,20);',f'simdgroup_load(b0,b+tn*20u+{kk}u,20,ulong2(0),true);',f'simdgroup_load(b1,b+(tn+16u)*20u+{kk}u,20,ulong2(0),true);','simdgroup_multiply_accumulate(c00,a0,b0,c00);','simdgroup_multiply_accumulate(c01,a0,b1,c01);','simdgroup_multiply_accumulate(c10,a1,b0,c10);','simdgroup_multiply_accumulate(c11,a1,b1,c11);','}']
            # Native Steel fragments assign two values per SIMD lane explicitly.
            # Keep the already-certified <=16 emitted source untouched.
            for kk in (0,8):
                replacements={
                    f'simdgroup_load(a0,a+tm*20u+{kk}u,20);':'\n'.join(f'a0.thread_elements()[{j}]=a[(tm+sm)*20u+{kk}u+sn+{j}u];' for j in (0,1)),
                    f'simdgroup_load(a1,a+(tm+16u)*20u+{kk}u,20);':'\n'.join(f'a1.thread_elements()[{j}]=a[(tm+16u+sm)*20u+{kk}u+sn+{j}u];' for j in (0,1)),
                    f'simdgroup_load(b0,b+tn*20u+{kk}u,20,ulong2(0),true);':'\n'.join(f'b0.thread_elements()[{j}]=b[(tn+sn+{j}u)*20u+{kk}u+sm];' for j in (0,1)),
                    f'simdgroup_load(b1,b+(tn+16u)*20u+{kk}u,20,ulong2(0),true);':'\n'.join(f'b1.thread_elements()[{j}]=b[(tn+16u+sn+{j}u)*20u+{kk}u+sm];' for j in (0,1))}
                lines=[replacements.get(line,line) for line in lines]
            if base+16<n:lines.append('threadgroup_barrier(mem_flags::mem_threadgroup);')
    lines+=['simdgroup_store(c00,y+tm*32u+tn,32);','simdgroup_store(c01,y+tm*32u+tn+16u,32);','simdgroup_store(c10,y+(tm+16u)*32u+tn,32);','simdgroup_store(c11,y+(tm+16u)*32u+tn+16u,32);','threadgroup_barrier(mem_flags::mem_threadgroup);']
    for i in range(8):
        lines+=['{',f'uint flat=tid+{i*128}u;uint r=flat/32u;uint d=col+flat%32u;',f'if(r<{n}u){{uint word=as_type<uint>(y[flat]);output[r*6144u+head*256u+d]=as_type<float>((word+0x7fffu+((word>>16)&1u))&0xffff0000u);}}','}']
    return '\n'.join(lines+['}'])+'\n'

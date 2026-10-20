"""Expand fixed Q/K score multiplication with native BF16 scale boundaries."""
from qwen_metal_unrolled_qmm import body


def mma_source(positions):
    if type(positions) is not int or not 13<=positions<=32:raise ValueError('Fixed MMA score tile candidate geometry13..32; numerical admission separate')
    n=positions
    code=body(256,n,n,split_count=1,input_storage='f32')
    code=code.replace('uint tile_n=threadgroup_position_in_grid.x*32u;','uint tile_n=0u;uint head=threadgroup_position_in_grid.x;')
    code=code.replace('uint tile_m=threadgroup_position_in_grid.y*32u;','uint tile_m=0u;')
    code=code.replace('uint k_start=threadgroup_position_in_grid.z*256u;','uint k_start=0u;')
    lines=code.splitlines();out=[];i=0
    while i<len(lines):
        line=lines[i]
        if line.startswith('xs[lr'):
            j=line.split('lr',1)[1].split('*',1)[0]
            out+= [f'float scaled{j}=mr{j}<{n}u?input[mr{j}*8192u+head*256u+kk{j}]*0.0625f:0.0f;',
                   f'uint scaled_word{j}=as_type<uint>(scaled{j});',
                   f'scaled_word{j}=((scaled_word{j}&0x7fffffffu)>0x7f800000u)?0x7fc00000u:(((scaled_word{j}&0x7fffffffu)<0x00800000u)?(scaled_word{j}&0x80000000u):scaled_word{j});',
                   f'xs[lr{j}*40u+lc{j}]=as_type<float>((scaled_word{j}+0x7fffu+((scaled_word{j}>>16)&1u))&0xffff0000u);']
        elif line.startswith('float wd'):
            j=line.split('wd',1)[1].split('=',1)[0]
            while not lines[i].startswith('ws[lr'):i+=1
            out+=[f'float wd{j}=nr{j}<{n}u?input[nr{j}*8192u+6144u+(head/6u)*256u+kk{j}]:0.0f;',lines[i]]
        else:out.append(line.replace(f'threadgroup_position_in_grid.z*{n*n}u',f'head*{n*n}u'))
        i+=1
    header='#include <metal_stdlib>\nusing namespace metal;\nkernel void qwen_fixed_attention_scores(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]){\n'
    return header+'\n'.join(out)+'\n}\n'


def source(positions):
    if type(positions) is not int or not 1<=positions<=15:raise ValueError('Fixed dense-wide fallback candidate geometry1..15 required; numerical admission separate')
    n=positions;passes=(n+4)//5;nv=(n+passes-1)//passes;key_tiles=(n+3)//4
    lines=['#include <metal_stdlib>','using namespace metal;',
           'kernel void qwen_fixed_attention_scores(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],uint sg [[simdgroup_index_in_threadgroup]]){',
           f'uint head=group/{passes*key_tiles}u;uint local=group%{passes*key_tiles}u;uint first=(local/{key_tiles}u)*{nv}u;uint out_key=(local%{key_tiles}u)*4u+sg;uint key=min(out_key,{n-1}u);']
    for v in range(nv):lines.append(f'float result{v}=0.0f;uint query{v}=min(first+{v}u,{n-1}u);')
    for block in range(2):
        lines+=['{',f'uint d=(lane+{block*32}u)*4u;uint kw=key*8192u+6144u+(head/6u)*256u+d;',
                'float4 wf=float4(input[kw],input[kw+1u],input[kw+2u],input[kw+3u]);']
        for v in range(nv):
            for j in range(4):
                lines+=[f'float x{v}_{j}=input[query{v}*8192u+head*256u+d+{j}u]*0.0625f;',f'uint w{v}_{j}=as_type<uint>(x{v}_{j});',f'w{v}_{j}=((w{v}_{j}&0x7fffffffu)>0x7f800000u)?0x7fc00000u:(((w{v}_{j}&0x7fffffffu)<0x00800000u)?(w{v}_{j}&0x80000000u):w{v}_{j});',f'x{v}_{j}=as_type<float>((w{v}_{j}+0x7fffu+((w{v}_{j}>>16)&1u))&0xffff0000u);']
            lines.append(f'result{v}+=dot(wf,float4(x{v}_0,x{v}_1,x{v}_2,x{v}_3));')
        lines.append('}')
    for v in range(nv):
        for shift in (16,8,4,2,1):lines.append(f'result{v}+=simd_shuffle_down(result{v},{shift}u);')
        lines.append(f'if(lane==0u&&out_key<{n}u&&first+{v}u<{n}u){{uint word=as_type<uint>(result{v});output[head*{n*n}u+(first+{v}u)*{n}u+out_key]=as_type<float>((word+0x7fffu+((word>>16)&1u))&0xffff0000u);}}')
    return '\n'.join(lines+['}'])+'\n'

"""Fixed Q4 matrix tiles, with projection iterations expanded at build time.

Each partition emits BF16 partials as F32 words. Split-partition reduction is
a separate numerical component, and this source does not admit a whole model.
"""


def partitions(width,rows,vectors):
    if any(not isinstance(v,int) or v<1 for v in (width,rows,vectors)) or width%64:
        raise ValueError('Complete group64 matrix geometry required')
    count=min(max(1,512//(((rows+31)//32)*((vectors+31)//32))),width//64)
    while count>1 and width%(count*64):count-=1
    return count


def body(width,rows,vectors,*,split_count=None,input_storage='bf16'):
    if input_storage not in ('bf16','f32'):
        raise ValueError('BF16 words or exact BF16-in-F32 storage required')
    split=partitions(width,rows,vectors) if split_count is None else split_count
    if not isinstance(split,int) or split<1 or width%(split*64):
        raise ValueError('Whole group64 partition boundaries required')
    span=width//split
    lines=['uint tid=thread_position_in_threadgroup.x;',
           'uint sg=simdgroup_index_in_threadgroup;',
           'uint tile_n=threadgroup_position_in_grid.x*32u;',
           'uint tile_m=threadgroup_position_in_grid.y*32u;',
           f'uint k_start=threadgroup_position_in_grid.z*{span}u;',
           'uint tm=(sg/2u)*8u;uint tn=(sg%2u)*8u;',
           'threadgroup float xs[1280];threadgroup float ws[1280];threadgroup float ys[1024];',
           'simdgroup_float8x8 c00(0.0f),c01(0.0f),c10(0.0f),c11(0.0f);']
    for kb in range(span//32):
        lines += ['{','threadgroup_barrier(mem_flags::mem_threadgroup);']
        for i in range(8):
            lines += [f'uint flat{i}=tid+{i*128}u;uint lr{i}=flat{i}/32u;uint lc{i}=flat{i}%32u;',
                      f'uint mr{i}=tile_m+lr{i};uint nr{i}=tile_n+lr{i};uint kk{i}=k_start+{kb*32}u+lc{i};',
                      f'xs[lr{i}*40u+lc{i}]=mr{i}<{vectors}u?as_type<float>(uint(input[mr{i}*{width}u+kk{i}])<<16):0.0f;',
                      f'float wd{i}=0.0f;if(nr{i}<{rows}u){{',
                      f'uint packed{i}=weights[nr{i}*{width//8}u+kk{i}/8u];',
                      f'float s{i}=as_type<float>(uint(scales[nr{i}*{width//64}u+kk{i}/64u])<<16);',
                      f'float b{i}=as_type<float>(uint(biases[nr{i}*{width//64}u+kk{i}/64u])<<16);',
                      f'float value{i}=s{i}*float((packed{i}>>((kk{i}%8u)*4u))&15u)+b{i};',
                      f'uint word{i}=as_type<uint>(value{i});wd{i}=as_type<float>((word{i}+0x7fffu+((word{i}>>16)&1u))&0xffff0000u);}}',
                      f'ws[lr{i}*40u+lc{i}]=wd{i};']
        lines.append('threadgroup_barrier(mem_flags::mem_threadgroup);')
        for kk in (0,8,16,24):
            lines += ['{','simdgroup_float8x8 a0,a1,b0,b1;',
                      f'simdgroup_load(a0,xs+tm*40u+{kk}u,40);',
                      f'simdgroup_load(a1,xs+(tm+16u)*40u+{kk}u,40);',
                      f'simdgroup_load(b0,ws+tn*40u+{kk}u,40,ulong2(0),true);',
                      f'simdgroup_load(b1,ws+(tn+16u)*40u+{kk}u,40,ulong2(0),true);',
                      'simdgroup_multiply_accumulate(c00,a0,b0,c00);',
                      'simdgroup_multiply_accumulate(c01,a0,b1,c01);',
                      'simdgroup_multiply_accumulate(c10,a1,b0,c10);',
                      'simdgroup_multiply_accumulate(c11,a1,b1,c11);','}']
        lines.append('}')
    lines += ['simdgroup_store(c00,ys+tm*32u+tn,32);',
              'simdgroup_store(c01,ys+tm*32u+tn+16u,32);',
              'simdgroup_store(c10,ys+(tm+16u)*32u+tn,32);',
              'simdgroup_store(c11,ys+(tm+16u)*32u+tn+16u,32);',
              'threadgroup_barrier(mem_flags::mem_threadgroup);']
    for i in range(8):
        lines += ['{',f'uint flat=tid+{i*128}u;uint mr=tile_m+flat/32u;uint nr=tile_n+flat%32u;',
                  f'if(mr<{vectors}u&&nr<{rows}u){{uint word=as_type<uint>(ys[flat]);output[threadgroup_position_in_grid.z*{vectors*rows}u+mr*{rows}u+nr]=as_type<float>((word+0x7fffu+((word>>16)&1u))&0xffff0000u);}}','}']
    text='\n'.join(lines)+'\n'
    if input_storage=='f32':
        import re
        text=re.sub(r'as_type<float>\(uint\(input\[([^\]]+)\]\)<<16\)',r'input[\1]',text)
    return text


def source(width,rows,vectors,*,name='qwen_fixed_qmm',input_storage='bf16'):
    import re
    if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*',name):raise ValueError('Safe kernel name required')
    storage='ushort' if input_storage=='bf16' else 'float'
    signature=f'kernel void {name}(device const {storage}* input [[buffer(0)]],device const uint* weights [[buffer(1)]],device const ushort* scales [[buffer(2)]],device const ushort* biases [[buffer(3)]],device float* output [[buffer(4)]],uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]])'+'{\n'
    return '#include <metal_stdlib>\nusing namespace metal;\n'+signature+body(width,rows,vectors,input_storage=input_storage)+'}\n'


def reduction_source(split_count,coordinates):
    signature='kernel void qwen_fixed_qmm_reduce(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]){\n'
    return '#include <metal_stdlib>\nusing namespace metal;\n'+signature+reduction_body(split_count,coordinates)+'}\n'


def reduction_body(split_count,coordinates):
    if any(not isinstance(v,int) or v<1 for v in (split_count,coordinates)) or split_count>256:
        raise ValueError('Fixed matrix split count up to256 and complete output coordinates required')
    # Native BF16 col_reduce_looped BM32/BN32 rounds each local addition to
    # BF16 before transposing the32 row totals for a float SIMD sum. One SIMD
    # per output preserves that reduction without the shared-memory transpose.
    if split_count==1:
        return f'uint row=threadgroup_position_in_grid.x;if(thread_index_in_simdgroup==0u&&row<{coordinates}u)output[row]=input[row];\n'
    if split_count<32:
        # Native col_reduce_small uses up to8 row workers. Each worker rounds
        # its strided running total to BF16; worker0 then adds workers1..7
        # sequentially, with a BF16 boundary after each addition.
        lines=['uint row=threadgroup_position_in_grid.x;',
               f'if(thread_index_in_simdgroup!=0u||row>={coordinates}u)return;']
        workers=min(8,split_count)
        for worker in range(workers):
            lines.append(f'float total{worker}=0.0f;')
            for part in range(worker,split_count,workers):
                lines.append(f'{{float value=input[{part*coordinates}u+row]+total{worker};uint word=as_type<uint>(value);total{worker}=as_type<float>((word+0x7fffu+((word>>16)&1u))&0xffff0000u);}}')
        for worker in range(1,workers):
            lines.append(f'{{float value=total{worker}+total0;uint word=as_type<uint>(value);total0=as_type<float>((word+0x7fffu+((word>>16)&1u))&0xffff0000u);}}')
        lines.append('output[row]=total0;')
        return '\n'.join(lines)+'\n'
    lines=['uint row=threadgroup_position_in_grid.x;uint lane=thread_index_in_simdgroup;',
           f'if(row>={coordinates}u)return;float total=0.0f;']
    for block in range((split_count+31)//32):
        part=f'({block*32}u+lane)'
        lines.append(f'if({part}<{split_count}u){{float value=input[{part}*{coordinates}u+row]+total;uint word=as_type<uint>(value);total=as_type<float>((word+0x7fffu+((word>>16)&1u))&0xffff0000u);}}')
    lines += ['float value=simd_sum(total);uint word=as_type<uint>(value);',
              'if(lane==0u)output[row]=as_type<float>((word+0x7fffu+((word>>16)&1u))&0xffff0000u);']
    return '\n'.join(lines)+'\n'

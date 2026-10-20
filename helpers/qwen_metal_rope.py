"""Fixed Qwen partial rotary math; certification remains component-specific."""
import ctypes
import struct


def body(positions,heads,*,offset=0):
    if not isinstance(positions,int) or not isinstance(heads,int) or positions<1 or heads not in (4,24) or not isinstance(offset,int) or offset<0 or offset+positions>262144:
        raise ValueError('Complete Qwen context positions and actual head geometry required')
    # Match the native host float log2f rather than approximating its constant
    # with a double log followed by an unspecified formatting conversion.
    library=ctypes.CDLL(None);library.log2f.argtypes=[ctypes.c_float];library.log2f.restype=ctypes.c_float
    bits=struct.unpack('<I',struct.pack('<f',library.log2f(1e7)))[0]
    return f'''uint index=thread_position_in_grid.x;
if(index>={positions*heads*256}u)return;
uint d=index%256u;uint row=index/256u;uint position=row/{heads}u;
if(d>=64u){{output[index]=input[index];return;}}
if(d>=32u)return;
float fraction=float(d)/32.0f;
float frequency=metal::exp2(-fraction*as_type<float>(0x{bits:08x}u));
float theta=float(position+{offset}u)*frequency;
float c=metal::fast::cos(theta);float s=metal::fast::sin(theta);
float first=input[index];float second=input[index+32u];
float a=first*c-second*s;float b=first*s+second*c;
uint aw=as_type<uint>(a);uint bw=as_type<uint>(b);
output[index]=as_type<float>((aw+0x7fffu+((aw>>16)&1u))&0xffff0000u);
output[index+32u]=as_type<float>((bw+0x7fffu+((bw>>16)&1u))&0xffff0000u);
'''


def source(positions,heads,*,offset=0):
    signature='kernel void qwen_fixed_rope(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint3 thread_position_in_grid [[thread_position_in_grid]]){\n'
    return '#include <metal_stdlib>\nusing namespace metal;\n'+signature+body(positions,heads,offset=offset)+'}\n'

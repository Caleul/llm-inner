"""Build-time inclusion of fixed elementwise GPU bodies in the owning closure."""
from qwen_metal_elementwise import source
from qwen_embedded_math import emit as math_emit


def emit(archive_builder,output,operation,width,inputs,name):
    expected={'embedding':1,'residual':2,'gated_product':3}
    if operation not in expected or len(inputs)!=expected[operation]:raise ValueError('Complete elementwise producers required')
    archive=archive_builder(source(width,operation),'qwen_fixed_'+operation,output)
    decl,gpu,meta=math_emit(archive,'qwen_fixed_'+operation,len(inputs)*width,width,(width+255)//256,256)
    body=f'let {name}={{let mut packed=Vec::with_capacity({len(inputs)*width});'
    body+=''.join(f'packed.extend_from_slice(&{value}[..]);' for value in inputs)
    body+='unsafe{let input=&packed[..];'+gpu+'}};'
    meta.update(operation=operation,outputDtype='BF16 expanded to F32',inputProducers=inputs,intermediateDtype='F32 for arithmetic; integer native cast at entry')
    return decl,body,meta

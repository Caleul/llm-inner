"""Pin or retarget only RMS gamma leaves, preserving certified producers."""
import ast
import hashlib
import struct
from direct_sympy_scalar import ScalarProgram
from direct_sympy_strings import syntax
from qwen_stream_projection import literal


def gamma_leaves(program):
    definitions=dict(program.definitions);leaves=[];inverse=None
    def boundary(name,function):
        if name not in definitions:raise ValueError('Missing complete RMS producer')
        node=syntax(definitions[name])
        if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Name) or node.func.id!=function or len(node.args)!=1:
            raise ValueError('Unexpected certified RMS boundary')
        return node.args[0]
    for i,out in enumerate(program.outputs):
        weighted=boundary(out,'RBF16')
        if not isinstance(weighted,ast.Name):raise ValueError('Missing weighted RMS producer')
        product=boundary(weighted.id,'R32')
        if not isinstance(product,ast.BinOp) or not isinstance(product.op,ast.Mult) or not isinstance(product.right,ast.Name):raise ValueError('Unexpected gamma producer association')
        try:coefficient=float(ast.literal_eval(product.left))
        except (ValueError,TypeError):raise ValueError('External RMS gamma dependency')
        unit=boundary(product.right.id,'RBF16')
        if not isinstance(unit,ast.Name):raise ValueError('Missing intermediate BF16 normalization')
        scaled=boundary(unit.id,'R32')
        if not isinstance(scaled,ast.BinOp) or not isinstance(scaled.op,ast.Mult) or not isinstance(scaled.left,ast.Name) or scaled.left.id!=program.inputs[i] or not isinstance(scaled.right,ast.Name):raise ValueError('RMS coordinate is not independently normalized')
        if inverse is None:inverse=scaled.right.id
        if inverse!=scaled.right.id:raise ValueError('Distinct inverse roots change shared normalization decision')
        leaves.append((weighted.id,coefficient,product.right.id))
    root=syntax(definitions[inverse])
    if not isinstance(root,ast.Call) or not isinstance(root.func,ast.Name) or root.func.id!='RMSRSqrt32':raise ValueError('Uncertified RMS root')
    return tuple(leaves)


def pin_gamma(program,reader,tensor,*,retarget=False):
    data,start,info=reader.tensors[tensor]
    if info['dtype']!='BF16' or info['shape']!=[len(program.inputs)] or len(program.outputs)!=len(program.inputs):raise ValueError('Complete checkpoint RMS geometry required')
    coefficients=bytes(data[start:start+2*len(program.inputs)]);leaves=gamma_leaves(program)
    replacements={}
    for i,(name,value,normalized) in enumerate(leaves):
        word=struct.unpack_from('<H',coefficients,2*i)[0]
        if not retarget and struct.unpack('<I',struct.pack('<f',value))[0]!=(word<<16):raise ValueError('RMS descriptor gamma differs from current checkpoint')
        if retarget:replacements[name]=f'R32({literal(word)} * {normalized})'
    if retarget:program=ScalarProgram(program.inputs,tuple((name,replacements.get(name,text)) for name,text in program.definitions),program.outputs).validate()
    return program,{'tensor':tensor,'coefficientSha256':hashlib.sha256(coefficients).hexdigest(),'gammaCoordinates':len(leaves),'retargeted':retarget,'producerAssociationPreserved':True,'intermediateBF16Preserved':True}

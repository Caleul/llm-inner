"""Compile-time scalar QMV producers using the existing string simplifier.

Numerical calls are working boundaries. A program from here is not admitted
as final Rust until those boundaries and the complete model are validated.
"""
from direct_sympy_scalar import ScalarProgram
from qwen_q4_checkpoint import bf16_fraction


class Producers:
    def __init__(self, compiler, width, offset=0):
        self.compiler = compiler
        self.inputs = tuple(f'X{i+1+offset}' for i in range(width))
        self.definitions = []
        self.serial = width + 1 + offset
        self.common = {}
        self.operations = {}

    def operation(self, template, *operands):
        key=(template,operands)
        if key in self.operations:
            return self.operations[key]
        text = template
        for i, operand in enumerate(operands):
            text = self.compiler.substitute(text, f'X{999999900+i}', operand, {})
        text = self.compiler.stabilize(text, {})
        if text in self.common:
            self.operations[key]=self.common[text]
            return self.common[text]
        name = f'X{self.serial}'
        self.serial += 1
        self.definitions.append((name, text))
        self.common[text] = name
        self.operations[key]=name
        return name

    def add(self, left, right, dtype='R32'):
        return self.operation(f'{dtype}(X999999900 + X999999901)', left, right)

    def multiply(self, left, right):
        return self.operation('R32(X999999900 * X999999901)', left, right)


def qmv_row(reader, name, row, compiler):
    """Build all dependencies of one genuine full-width projection row.

    Fused scale/dot accumulation and ascending SIMD reduction match the
    full-row native diagnostic corpus; a full-domain certificate is separate.
    """
    return qmv_rows(reader, name, (row,), compiler)


def qmv_rows(reader, name, rows, compiler, *, offset=0):
    info = reader.tensors[name][2]
    if info['dtype'] != 'U32' or len(info['shape']) != 2:
        raise ValueError('QMV requires packed Q4 matrix storage')
    rows = tuple(rows)
    if not rows or len(set(rows)) != len(rows) or any(not 0 <= row < info['shape'][0] for row in rows):
        raise ValueError('Invalid projection rows')
    width = info['shape'][1] * 8
    if width % 512:
        raise ValueError('Unsupported qmv_fast alignment')
    builder = Producers(compiler, width, offset)
    outputs = tuple(_row(reader, name, row, builder, width) for row in rows)
    from qwen_scalar_prune import prune
    return prune(ScalarProgram(builder.inputs, tuple(builder.definitions), outputs).validate())


def _row(reader, name, row, builder, width):
    prefix = name.removesuffix('.weight')
    lanes = ['0.0'] * 32
    for block in range(0, width, 512):
        for lane in range(32):
            start = block + lane * 16
            scale = repr(float(bf16_fraction(reader.stored(prefix+'.scales', row, start//64))))
            bias = repr(float(bf16_fraction(reader.stored(prefix+'.biases', row, start//64))))
            packed = [reader.stored(name, row, start//8+i) for i in range(2)]
            total = '0.0'
            dot = '0.0'
            for group in range(4):
                subtotal = builder.inputs[start+group*4]
                products = []
                for i in range(4):
                    offset = group*4+i
                    value = builder.inputs[start+offset]
                    if i:
                        subtotal = builder.add(subtotal, value, 'RBF16')
                        value = builder.operation('R32(X999999900 / X999999901)', value, repr(float(16**i)))
                    coefficient = ((packed[offset//8] >> (4*(offset%8))) & 15) * 16**i
                    products.append(builder.multiply(value, repr(float(coefficient))))
                total = builder.add(total, subtotal)
                partial = products[0]
                for product in products[1:]:
                    partial = builder.add(partial, product)
                dot = builder.add(dot, partial)
            contribution = builder.operation('FMA32(X999999900, X999999901, X999999902)', scale, dot, builder.multiply(total, bias))
            lanes[lane] = builder.add(lanes[lane], contribution)
    for shift in [1, 2, 4, 8, 16]:
        old = lanes[:]
        for lane in range(32-shift):
            lanes[lane] = builder.add(old[lane], old[lane+shift])
    output = builder.operation('RBF16(X999999900)', lanes[0])
    return output

"""Incremental, exact BF16/Q4-affine scalar access for compilation.

The checkpoint is a compile-time input; this reader must never enter Rust runtime.
"""
from contextlib import ExitStack
from fractions import Fraction
import json
import mmap
from pathlib import Path
import struct


def bf16_fraction(bits):
    sign = -1 if bits & 0x8000 else 1
    exponent = (bits >> 7) & 255
    mantissa = bits & 127
    if exponent == 255:
        raise ValueError('Nonfinite BF16 checkpoint value')
    return sign * Fraction(mantissa if exponent == 0 else 128 + mantissa) * Fraction(2) ** (exponent - 134 if exponent else -133)


def round_bf16(value):
    """Round an exact rational once, ties to even; preserve nonzero sign."""
    if not value:
        return 0
    sign = 0x8000 if value < 0 else 0
    value = abs(value)
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < Fraction(2) ** exponent:
        exponent -= 1
    step = max(-133, exponent - 7)
    scaled = value / Fraction(2) ** step
    whole, remainder = divmod(scaled.numerator, scaled.denominator)
    whole += 2 * remainder > scaled.denominator or (2 * remainder == scaled.denominator and whole % 2 == 1)
    if whole == 256:
        whole = 128
        exponent += 1
    if exponent > 127:
        raise ValueError('BF16 dequantization overflow')
    payload = whole if exponent < -126 else ((exponent + 127) << 7) + whole - 128
    return sign | payload


class QwenQ4Checkpoint:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.config = json.loads((self.directory / 'config.json').read_text())
        if self.config.get('model_type') != 'qwen3_5':
            raise ValueError('Expected Qwen3.8/Qwen3.5 architecture')
        if self.config.get('quantization') != {'group_size': 64, 'bits': 4, 'mode': 'affine'}:
            raise ValueError('Expected certified Q4 affine group-64 storage')
        self.tensors = {}
        self.stack = ExitStack()

    def __enter__(self):
        try:
            for path in sorted(self.directory.glob('*.safetensors')):
                stream = self.stack.enter_context(path.open('rb'))
                data = self.stack.enter_context(mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ))
                size = struct.unpack_from('<Q', data)[0]
                header = json.loads(data[8:8 + size])
                for name, info in header.items():
                    if name == '__metadata__':
                        continue
                    if name in self.tensors:
                        raise ValueError('Duplicate tensor: ' + name)
                    self.tensors[name] = (data, 8 + size + info['data_offsets'][0], info)
            if not self.tensors:
                raise ValueError('No checkpoint shards')
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def stored(self, name, row, column=None):
        data, start, info = self.tensors[name]
        if column is None:
            if len(info['shape']) != 1 or not 0 <= row < info['shape'][0]:
                raise ValueError('Invalid scalar vector coordinate')
            index = row
        else:
            if len(info['shape']) != 2 or not 0 <= row < info['shape'][0] or not 0 <= column < info['shape'][1]:
                raise ValueError('Invalid scalar matrix coordinate')
            index = row * info['shape'][1] + column
        if info['dtype'] == 'BF16':
            return struct.unpack_from('<H', data, start + 2 * index)[0]
        if info['dtype'] == 'U32':
            return struct.unpack_from('<I', data, start + 4 * index)[0]
        raise ValueError('Uncertified storage dtype: ' + info['dtype'])

    def weight_bits(self, name, row, column):
        prefix = name.removesuffix('.weight')
        if self.tensors[name][2]['dtype'] == 'BF16':
            return self.stored(name, row, column)
        packed = self.stored(name, row, column // 8)
        integer = (packed >> (4 * (column % 8))) & 15
        scale = bf16_fraction(self.stored(prefix + '.scales', row, column // 64))
        bias = bf16_fraction(self.stored(prefix + '.biases', row, column // 64))
        return round_bf16(integer * scale + bias)

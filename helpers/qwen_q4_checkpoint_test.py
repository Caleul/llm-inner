import json
from pathlib import Path
import struct
import tempfile
import unittest
from fractions import Fraction

from qwen_q4_checkpoint import QwenQ4Checkpoint, bf16_fraction, round_bf16


class Q4ReaderTests(unittest.TestCase):
    def test_every_finite_nonzero_bf16_roundtrips(self):
        for bits in range(65536):
            if (bits >> 7) & 255 == 255 or bits & 0x7fff == 0:
                continue
            self.assertEqual(round_bf16(bf16_fraction(bits)), bits)

    def test_midpoint_ties_and_subnormal_boundary(self):
        self.assertEqual(round_bf16(Fraction(257, 256)), 0x3f80)
        self.assertEqual(round_bf16(Fraction(259, 256)), 0x3f82)
        self.assertEqual(round_bf16(Fraction(255) * Fraction(2) ** -134), 128)
        self.assertEqual(round_bf16(-Fraction(2) ** -134), 0x8000)

    def test_nibbles_and_group_boundary_use_distinct_scales(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'config.json').write_text(json.dumps({'model_type': 'qwen3_5',
                'quantization': {'group_size': 64, 'bits': 4, 'mode': 'affine'}}))
            # Two groups: first scale=1 bias=-2, second scale=2 bias=1.
            packed = struct.pack('<16I', *([0x76543210] * 16))
            scales = struct.pack('<2H', 0x3f80, 0x4000)
            biases = struct.pack('<2H', 0xc000, 0x3f80)
            header = {'p.weight': {'dtype': 'U32', 'shape': [1, 16], 'data_offsets': [0, 64]},
                      'p.scales': {'dtype': 'BF16', 'shape': [1, 2], 'data_offsets': [64, 68]},
                      'p.biases': {'dtype': 'BF16', 'shape': [1, 2], 'data_offsets': [68, 72]}}
            encoded = json.dumps(header).encode()
            (root / 'model.safetensors').write_bytes(struct.pack('<Q', len(encoded)) + encoded + packed + scales + biases)
            with QwenQ4Checkpoint(root) as reader:
                for column in range(128):
                    value = column % 8 - 2 if column < 64 else 2 * (column % 8) + 1
                    self.assertEqual(reader.weight_bits('p.weight', 0, column), round_bf16(Fraction(value)))
                with self.assertRaises(ValueError):
                    reader.weight_bits('p.weight', 0, 128)


if __name__ == '__main__':
    unittest.main()

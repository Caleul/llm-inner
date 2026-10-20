import unittest
from qwen_metal_swiglu import source

class SwiGluEmissionTests(unittest.TestCase):
    def test_bf16_intermediates_preserved_without_runtime_iterations(self):
        text=source(17408)
        self.assertNotRegex(text,r'\b(for|while|do)\b')
        self.assertIn('input[17408u+i]',text);self.assertIn('i>=17408u',text)
        self.assertEqual(text.count('+0x7fffu+'),6)
        self.assertIn('metal::precise::exp(metal::abs(x))',text)
        self.assertEqual(text.count('0x7fc00000u'),6)
    def test_missing_or_fractional_geometry_rejected(self):
        for width in (0,-1,1.5):
            with self.assertRaises(ValueError):source(width)

if __name__=='__main__':unittest.main()

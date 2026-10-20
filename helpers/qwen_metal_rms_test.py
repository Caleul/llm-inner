import unittest
from qwen_metal_rms import source


class FixedRmsTests(unittest.TestCase):
    def test_complete_two_tile_schedule_and_rounding(self):
        text=source([16256]*5120)
        self.assertNotRegex(text,r'\b(for|while|do)\b')
        self.assertIn('4096u+lid*4u<5120u',text)
        self.assertEqual(text.count('float x'),8)
        self.assertEqual(text.count('+0x7fffu+'),16)
        self.assertIn('sum/5120.0f',text)
        self.assertEqual(text.count('simd_sum('),2)

    def test_unowned_coefficients_or_invalid_geometry_rejected(self):
        for gamma in ([],[65536],[1.0],[-1]):
            with self.assertRaises(ValueError):source(gamma)
        for threads in (0,31,33,2048):
            with self.assertRaises(ValueError):source([16256]*5120,threads=threads)


if __name__=='__main__':unittest.main()

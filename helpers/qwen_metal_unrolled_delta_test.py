import unittest
from qwen_metal_unrolled_delta import source

class ChronologicalMetalTests(unittest.TestCase):
    def test_no_runtime_iteration_or_persistent_state_and_causal_prefix(self):
        one=source(1);four=source(4)
        self.assertNotRegex(four,r'\b(for|while|do)\b')
        self.assertNotIn('state_in',four);self.assertIn('float state0=0.0f',four)
        boundary='if(lane==0u)output[0u+row]'
        self.assertEqual(one.split(boundary)[0],four.split(boundary)[0])
        self.assertIn('simd_shuffle(',four)
        self.assertIn('row>=6144u',four);self.assertIn('kh=head/3u',four)
        self.assertIn('output[24576u+row*128u+lane*4u+3u]=state3',four)
    def test_incomplete_or_outside_checkpoint_geometry_rejected(self):
        for value in (0,262145,1.5):
            with self.assertRaises(ValueError):source(value)
        for kwargs in ({'key_heads':0},{'key_heads':5},{'value_width':127}):
            with self.assertRaises(ValueError):source(1,**kwargs)

if __name__=='__main__':unittest.main()

import unittest
from qwen_metal_convolution import source


class FixedConvolutionTests(unittest.TestCase):
    def test_chronological_taps_and_bf16_silu_boundaries(self):
        text=source([[1,2,3,4],[5,6,7,8]])
        self.assertNotRegex(text,r'\b(for|while|do)\b')
        self.assertEqual(text.count('acc=fma('),4)
        self.assertEqual(text.count('acc=fma(0.0f,'),3)
        self.assertIn('acc=fma(input[i],',text)
        self.assertEqual(text.count('+0x7fffu+'),6)
        self.assertNotIn('*up',text)

    def test_incomplete_producers_rejected(self):
        for weights in ([],[[1,2,3]],[[1,2,3,65536]],[[1,2,3,4.0]]):
            with self.assertRaises(ValueError):source(weights)

    def test_all_causal_taps_without_projection_or_time_loops(self):
        text=source([[1,2,3,4],[5,6,7,8]],positions=13)
        self.assertNotRegex(text,r'\b(for|while|do)\b')
        self.assertIn('if(i>=26u)return',text)
        self.assertIn('position>=3u?input[i-6u]:0.0f',text)
        self.assertIn('conv_words[channel*4u+0u]',text)
        self.assertEqual(text.count('acc=fma('),4)
        for invalid in (0,262145,True):
            with self.assertRaises(ValueError):source([[1,2,3,4]],positions=invalid)


if __name__=='__main__':unittest.main()

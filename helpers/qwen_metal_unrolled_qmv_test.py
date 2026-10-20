import re,unittest
from qwen_metal_unrolled_qmv import source
class FixedProjectionTests(unittest.TestCase):
 def test_complete_geometry_has_no_runtime_iteration(self):
  text=source(5120,10240)
  self.assertNotRegex(text,r'\b(for|while|do)\b')
  self.assertIn('row>=10240u',text)
  self.assertIn('4608u+lane*16u',text)
  self.assertIn('weights[row*640u',text)
  self.assertIn('scales[row*80u',text)
  self.assertEqual(text.count('simd_shuffle_down'),5)
  self.assertEqual(len(re.findall(r'float p\d+=\(fma\(',text)),10)
 def test_reject_incomplete_geometry_and_injected_symbol(self):
  for width,rows in ((0,1),(511,1),(513,1),(512,0)):
   with self.assertRaises(ValueError):source(width,rows)
  with self.assertRaises(ValueError):source(512,1,name='x;return')
if __name__=='__main__':unittest.main()

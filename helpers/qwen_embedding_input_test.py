import shutil,subprocess,tempfile,unittest
from pathlib import Path
from qwen_embedding_input import entry,expression

class EmbeddingDtypeTests(unittest.TestCase):
    def test_complete_embedding_conversion_precedes_use(self):
        text=entry(5120)
        self.assertIn('input[0]',text);self.assertIn('input[5119]',text)
        self.assertEqual(text.count('let w='),5120)
        self.assertNotRegex(text,r'\b(for|while)\b')
        self.assertTrue(text.endswith('let input=&converted[..];\n'))
        with self.assertRaises(ValueError):entry(0)
    @unittest.skipUnless(shutil.which('rustc'),'Rust compiler required')
    def test_native_ties_zero_overflow_and_nan_conversion(self):
        values=[0,0x80000000,0x3f808000,0x3f818000,0xbf808000,0x7f7fffff,0xff7fffff,0x7f800001]
        expected=[0,0x80000000,0x3f800000,0x3f820000,0xbf800000,0x7f800000,0xff800000,0x7fc00000]
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);text='fn main(){'
            for word in values:text+='println!("{}",('+expression(f'f32::from_bits({word}u32)')+' as f32).to_bits());'
            (p/'test.rs').write_text(text+'}')
            subprocess.run(['rustc',str(p/'test.rs'),'-o',str(p/'test')],check=True,capture_output=True)
            actual=list(map(int,subprocess.check_output([str(p/'test')]).split()))
            self.assertEqual(actual,expected)

if __name__=='__main__':unittest.main()

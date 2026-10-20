"""Check owned array lifetime, exact words and preserved bounds failures."""
import struct,subprocess,tempfile,unittest
from pathlib import Path
from qwen_reduce_owned_borrows import reduce


class OwnedBorrowReductionTest(unittest.TestCase):
    def test_arrays_and_checked_named_slices_keep_exact_input_words(self):
        source=r'''pub fn predict_vectors(input:&[f32])->Vec<f32>{
let values={let input=&[input[0],input[1]][..];let churn=vec![123.0f32;65536];std::hint::black_box(&churn);input.to_vec()};
let output={let input=&values[0..2];input.to_vec()};output}
use std::io::Write;fn main(){let values=if std::env::args().len()>1{vec![1.0f32]}else{vec![-0.0f32,f32::from_bits(0x7fc01234)]};for value in predict_vectors(&values){std::io::stdout().write_all(&value.to_le_bytes()).unwrap();}}'''
        text,report=reduce(source);self.assertEqual(report['rewrittenInputSlices'],2);self.assertEqual(report['explicitOwnedArrayProducers'],1);self.assertTrue(report['boundsChecksPreserved'])
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);rust=root/'probe.rs';rust.write_text(text);binary=root/'probe'
            subprocess.run(['rustc','--edition=2021','-Copt-level=2',str(rust),'-o',str(binary)],check=True,capture_output=True)
            self.assertEqual(subprocess.check_output([str(binary)]),struct.pack('<2I',0x80000000,0x7fc01234))
            failed=subprocess.run([str(binary),'--bad'],capture_output=True);self.assertNotEqual(failed.returncode,0);self.assertIn(b'index out of bounds',failed.stderr)
    def test_mutable_input_view_cannot_be_silently_changed(self):
        with self.assertRaisesRegex(ValueError,'Immutable'):reduce('fn f(){let mut x=[1.0f32];let input=&mut x[..];input[0]=2.0;}')
    def test_undefined_syntax_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'syntax'):reduce('fn f(){let input=&x[;')

if __name__=='__main__':unittest.main()

"""Verify checked projection copies preserve words, order and bounds failures."""
import struct,subprocess,tempfile,unittest
from pathlib import Path
from qwen_checked_projection_reads import lower


class CheckedProjectionReadsTest(unittest.TestCase):
    def test_read_copies_keep_bits_with_one_snapshot_per_producer(self):
        source=r'''pub fn predict_vectors(input:&[f32])->Vec<f32>{let projected_a=input.to_vec();let projected_b=projected_a.clone();let output=[projected_a[0],projected_a[1],projected_b[1],projected_b[0]];output.to_vec()}
use std::io::Write;fn main(){let data=if std::env::args().len()>1{vec![1.0f32]}else{vec![-0.0f32,f32::from_bits(0x7fc01234)]};for value in predict_vectors(&data){std::io::stdout().write_all(&value.to_le_bytes()).unwrap();}}'''
        text,report=lower(source);self.assertEqual(report['checkedScalarProjectionReads'],4);self.assertEqual(report['pointerSnapshots'],2)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);rust=root/'probe.rs';rust.write_text(text);binary=root/'probe'
            subprocess.run(['rustc','--edition=2021','-Copt-level=2',str(rust),'-o',str(binary)],check=True,capture_output=True)
            self.assertEqual(subprocess.check_output([str(binary)]),struct.pack('<4I',0x80000000,0x7fc01234,0x7fc01234,0x80000000))
            self.assertNotEqual(subprocess.run([str(binary),'--bad'],capture_output=True).returncode,0)
    def test_mutation_is_not_rewritten_as_a_copy(self):
        with self.assertRaisesRegex(ValueError,'Immutable'):lower('fn f(){let mut projected_a=vec![1.0f32];projected_a[0]=2.0;}')
    def test_index_side_effects_cannot_move_before_snapshot(self):
        with self.assertRaisesRegex(ValueError,'Pure'):lower('fn f(){let projected_a=vec![1.0f32];let value=projected_a[compute_index()];}')

if __name__=='__main__':unittest.main()

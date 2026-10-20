"""Exact byte expansion keeps large inline math branches assemblable."""
import json
from pathlib import Path
import platform
import struct
import subprocess
import tempfile
import unittest
from qwen_context_arm_blobs import expand


class ArmBlobsTest(unittest.TestCase):
    def test_words_are_exact_and_other_literals_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'math.bin';p.write_bytes(struct.pack('<II',0xd503201f,0xd2800020))
            source='asm!('+json.dumps('.incbin "'+str(p)+'"')+');let label="ordinary";'
            result,report=expand(source)
            self.assertIn('.inst 0xd503201f\\n.inst 0xd2800020',result)
            self.assertIn('let label="ordinary";',result)
            self.assertEqual(report['expandedInlineArmBlobs'][0]['bytes'],8)
    @unittest.skipUnless(platform.system()=='Darwin' and platform.machine()=='arm64','Native ARM64 executable required')
    def test_branch_over_more_than_one_megabyte_runs_both_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);blob=root/'math.bin';blob.write_bytes(struct.pack('<I',0xd503201f)*300000)
            source='fn main(){if std::env::args().len()==1{unsafe{core::arch::asm!('+json.dumps('.incbin "'+str(blob)+'"')+',options(nomem,nostack));}println!("executed");}else{println!("skipped");}}'
            result,report=expand(source);rust=root/'main.rs';rust.write_text(result)
            subprocess.run(['rustc','--edition=2021',str(rust),'-o',str(root/'probe')],check=True,capture_output=True)
            self.assertEqual(subprocess.check_output([str(root/'probe')]),b'executed\n')
            self.assertEqual(subprocess.check_output([str(root/'probe'),'skip']),b'skipped\n')
            self.assertEqual(report['expandedInlineArmBlobs'][0]['bytes'],1200000)


if __name__=='__main__':unittest.main()

import subprocess,sys,tempfile,unittest
from pathlib import Path
from qwen_compact_assembly_literals import compact


class AssemblyLiteralTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform=='darwin','Native Mach-O assembly fixture')
    def test_all_byte_patterns_preserve_native_object(self):
        with tempfile.TemporaryDirectory() as scratch:
            p=Path(scratch);words=''.join('\\'+format(v,'03o') for v in range(256))*32
            source=p/'original.s';source.write_text('.section __DATA,__data\n.globl _closed_bytes\n_closed_bytes:\n.ascii "'+words+'"\n.asciz "'+words+'"\n')
            certificate=compact(source,p/'compact.s',p/'literal.bin')
            self.assertEqual(certificate['literalBytes'],16385)
            self.assertFalse(certificate['runtimeSidecarRequired'])
            self.assertEqual((p/'literal.bin').read_bytes(),bytes(range(256))*64+b'\0')
            for name in ('original','compact'):subprocess.run(['clang','-c',str(p/(name+'.s')),'-o',str(p/(name+'.o'))],check=True,capture_output=True)
            self.assertEqual((p/'original.o').read_bytes(),(p/'compact.o').read_bytes())

    def test_unknown_byte_escape_rejected(self):
        with tempfile.TemporaryDirectory() as scratch:
            p=Path(scratch);(p/'source.s').write_text('.ascii "\\q"\n')
            with self.assertRaises(ValueError):compact(p/'source.s',p/'out.s',p/'data.bin',minimum=1)

if __name__=='__main__':unittest.main()

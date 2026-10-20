import json,struct,tempfile,unittest
from pathlib import Path
from qwen_shared_constants import SharedConstants,verify_prefix
from qwen_structural_metal import emit_lines
from qwen_structural_compiler import restore
from direct_sympy_strings import syntax

class SharedConstantsTests(unittest.TestCase):
    def test_untagged_state_rejected_without_mutation(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'untagged.sqlite';db=sqlite3.connect(path)
            db.executescript('CREATE TABLE metadata(key TEXT,value TEXT);CREATE TABLE constants(id INTEGER PRIMARY KEY,word INTEGER UNIQUE);INSERT INTO constants VALUES (0,0);');db.close()
            before=path.read_bytes()
            with self.assertRaisesRegex(ValueError,'no provenance'):SharedConstants(path,{'checkpoint':'fixture'})
            self.assertEqual(path.read_bytes(),before)

    def test_verified_prefix_survives_append_and_rejects_changed_words(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with SharedConstants(root/'pool.sqlite',{'checkpoint':'fixture'}) as pool:
                pool.word(0);first=pool.export(root/'pool.bin');pool.word(0x80000000);pool.export(root/'pool.bin')
                self.assertEqual(verify_prefix(first),4)
                data=(root/'pool.bin').read_bytes();(root/'pool.bin').write_bytes(bytes([1])+data[1:])
                with self.assertRaisesRegex(ValueError,'prefix changed'):verify_prefix(first)

    def test_bit_identity_resume_and_contexts_share_one_pool(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);database=root/'constants.sqlite';identity={'checkpoint':'fixture','backend':'g15s','dtype':'F32 words'}
            with SharedConstants(database,identity) as pool:
                self.assertEqual(pool.word(0),0);self.assertEqual(pool.word(0x80000000),1);self.assertEqual(pool.word(0),0)
                document={'inputs':['X1'],'definitions':[],'outputs':[restore(syntax('R32(X1*2.0)'))],'provenance':{'dtype':'BF16'}}
                first='\n'.join(emit_lines(document,1,constant_pool=pool));second='\n'.join(emit_lines(document,2,constant_pool=pool))
                self.assertIn('compiled_constants[2u]',first);self.assertIn('compiled_constants[2u]',second)
                self.assertIn('compiled_constants [[buffer(2)]]',first)
                report=pool.export(root/'constants.bin');self.assertEqual(report['prefixWords'],3)
                self.assertEqual((root/'constants.bin').read_bytes(),struct.pack('<III',0,0x80000000,0x40000000))
            with SharedConstants(database,identity) as pool:self.assertEqual(pool.word(0x40000000),2)
            with self.assertRaisesRegex(ValueError,'identity changed'):SharedConstants(database,{'checkpoint':'changed'})

if __name__=='__main__':unittest.main()

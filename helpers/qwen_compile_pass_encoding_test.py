import json
import tempfile
import unittest
from pathlib import Path
from qwen_compile_store import CompileStore,encode_pass_event,decode_pass_event
from direct_sympy_scalar import ScalarProgram

class PassEncodingTests(unittest.TestCase):
    def test_lossless_legacy_and_compressed_events_keep_order(self):
        events=[{'pass':'legacy','decisions':1},{'pass':'factor-simplify','proofs':['same proof']*1000}]
        self.assertIsInstance(encode_pass_event(events[1]),bytes)
        self.assertLess(len(encode_pass_event(events[1])),len(json.dumps(events[1])))
        with tempfile.TemporaryDirectory() as directory:
            with CompileStore(Path(directory)/'compiler.sqlite',('X1',),{}) as store:
                store.db.execute('INSERT INTO passes(event) VALUES (?)',(json.dumps(events[0]),))
                store.db.execute('INSERT INTO passes(event) VALUES (?)',(encode_pass_event(events[1]),))
                self.assertEqual(list(store.pass_events()),events)
                before=store.db.execute('SELECT COUNT(*) FROM passes').fetchone()[0]
                store.db.commit()
                output=store.append('resolved',ScalarProgram(('X1',),(('X2','R32(X1+1.0)'),),('X2',)))
                decoded=list(store.pass_events())
                self.assertGreater(len(decoded),before)
                self.assertTrue(store.resolved(output[0]))
                self.assertEqual(len(decoded),store.db.execute('SELECT COUNT(*) FROM passes').fetchone()[0])
        with self.assertRaises(Exception):decode_pass_event(b'QWEN_PASS_Z1\0corrupt')

if __name__=='__main__':unittest.main()

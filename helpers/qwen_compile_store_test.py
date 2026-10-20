import tempfile
import unittest
import hashlib
import json
import sqlite3
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_compile_store import CompileStore


class CompileStoreTests(unittest.TestCase):
    def test_incompatible_legacy_state_is_rejected_without_schema_or_byte_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'legacy.sqlite'
            with sqlite3.connect(path) as database:
                database.execute('CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
                database.execute('CREATE TABLE producers(id INTEGER PRIMARY KEY,expression TEXT NOT NULL)')
                database.execute('INSERT INTO metadata VALUES (?,?)',('provenance',json.dumps({'version':1,'inputs':['X1'],'provenance':{}})))
                database.execute('INSERT INTO producers VALUES (?,?)',(1,'R32(X1+1.0)'))
            before=hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):CompileStore(path,('X1',),{})
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),before)
    def test_complete_input_closure_and_shared_identity_survive_resume(self):
        first=ScalarProgram(('X1',),(('X2','R32(X1*2.0)'),),('X2',))
        second=ScalarProgram(('X1',),(('X2','R32(X1+1.0)'),),('X2','X1'))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'compiler.sqlite'
            with CompileStore(path,('X1',),{'checkpoint':'test','domain':[1,262144]}) as store:
                outputs=store.append('first',first)
                output=store.append('second',second,{'X1':outputs[0]})
                candidate=store.program(output)
                self.assertEqual(candidate.inputs,('X1',));self.assertEqual(len(candidate.definitions),2)
                self.assertEqual(store.db.execute('SELECT COUNT(*) FROM producers WHERE structured IS NOT NULL').fetchone()[0],2)
                self.assertGreater(store.db.execute('SELECT COUNT(*) FROM passes').fetchone()[0],0)
            with CompileStore(path,('X1',),{'checkpoint':'test','domain':[1,262144]}) as store:
                self.assertEqual(store.append('first',first),outputs)
                self.assertEqual(store.program(output),candidate)
            with self.assertRaises(ValueError):CompileStore(path,('X1',),{'checkpoint':'changed'})
    def test_failed_stage_is_atomic_and_residual_activation_is_rejected(self):
        bad=ScalarProgram(('X1',),(('X2','Unknown(X1)'),),('X2',))
        good=ScalarProgram(('X1',),(('X2','R32(X1+1.0)'),),('X2',))
        with tempfile.TemporaryDirectory() as directory:
            with CompileStore(Path(directory)/'compiler.sqlite',('X1',),{}) as store:
                with self.assertRaises(ValueError):store.append('bad',bad)
                self.assertEqual(store.db.execute('SELECT COUNT(*) FROM producers').fetchone()[0],0)
                self.assertEqual(store.append('good',good),('X2',))
                with self.assertRaises(ValueError):store.append('unbound',good,{'X1':'X500'})
                with self.assertRaises(ValueError):store.append('external',good,{'X1':'WEIGHT'})
                self.assertEqual(store.db.execute('SELECT COUNT(*) FROM stages').fetchone()[0],1)


if __name__=='__main__':unittest.main()

import hashlib
import sqlite3
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_compile_store import CompileStore
from qwen_migrate_identical_reuse import FILES,migrate


class MigrationTests(unittest.TestCase):
    archive=Path(__file__).resolve().parents[1]/'artifacts/qwen-structural-compiler/complete-compiler-sources-v1.tar.gz'

    def previous_store(self,root):
        old=root/'previous';old.mkdir()
        with tarfile.open(self.archive) as tar:
            for name in FILES:(old/name).write_bytes(tar.extractfile('helpers/'+name).read())
        module=types.ModuleType('previous_store');module.__file__=str(old/FILES[0])
        exec(compile((old/FILES[0]).read_text(),module.__file__,'exec'),module.__dict__)
        return module.CompileStore

    def test_preserved_source_and_identical_resumed_closure(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);previous=self.previous_store(root)
            source=root/'original.sqlite';target=root/'migrated.sqlite';provenance={'checkpoint':'migration-smoke'}
            program=ScalarProgram(('X1',),(('X2','R32(X1*2.0)'),('X3','R32(X2+1.0)')),('X3',))
            with previous(source,('X1',),provenance) as store:
                outputs=store.append('whole-fixture',program);candidate=store.program(outputs)
            digest=hashlib.sha256(source.read_bytes()).hexdigest()
            report=migrate(source,target,self.archive)
            with CompileStore(target,('X1',),provenance) as store:
                self.assertEqual(store.append('whole-fixture',program),outputs)
                self.assertEqual(store.program(outputs),candidate)
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),digest)
            self.assertEqual(report['verifiedProducers'],2)
            self.assertFalse(report['wholeModelParity'])

    def test_inconsistent_structured_expression_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);previous=self.previous_store(root);source=root/'original.sqlite'
            with previous(source,('X1',),{}) as store:
                store.append('fixture',ScalarProgram(('X1',),(('X2','R32(X1*2.0)'),),('X2',)))
            with sqlite3.connect(source) as db:db.execute("UPDATE producers SET expression='R32(X999+1.0)'")
            digest=hashlib.sha256(source.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,'Diagnostic expression differs'):
                migrate(source,root/'candidate.sqlite',self.archive)
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),digest)


if __name__=='__main__':unittest.main()

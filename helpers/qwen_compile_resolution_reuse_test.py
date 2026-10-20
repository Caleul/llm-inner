"""Admission-local dependency checks; no persistent activation or proof cache."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from qwen_compile_store import CompileStore
from direct_sympy_strings import syntax

class ResolutionReuseTests(unittest.TestCase):
    def test_repeated_dependency_checked_once_in_read_only_admission(self):
        with tempfile.TemporaryDirectory() as directory,CompileStore(Path(directory)/'compiler.sqlite',('X1','X2'),{}) as store:
            value=store.intern(syntax('R32(X1+X2)'));store.db.commit()
            with patch.object(store,'resolved',wraps=store.resolved) as checked:
                output=store.intern(syntax(f'FMA32({value},{value},{value})'))
                self.assertEqual(checked.call_count,1)
            self.assertTrue(store.resolved(output))
            store.db.commit()
            store.db.execute('DELETE FROM producers WHERE id=?',(int(value[1:])-store.offset,));store.db.commit()
            with self.assertRaisesRegex(ValueError,'Unresolved global producer'):
                store.intern(syntax(f'R32({value}+X1)'))

    def test_rolled_back_dependency_never_survives_into_next_admission(self):
        with tempfile.TemporaryDirectory() as directory,CompileStore(Path(directory)/'compiler.sqlite',('X1','X2'),{}) as store:
            serial=store.serial;store.db.execute('BEGIN IMMEDIATE')
            value=store.intern(syntax('R32(X1+X2)'))
            self.assertTrue(store.resolved(value));store.db.rollback();store.serial=serial
            with self.assertRaisesRegex(ValueError,'Unresolved global producer'):
                store.intern(syntax(f'FMA32({value},X1,X2)'))

if __name__=='__main__':unittest.main()

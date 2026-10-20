import json
import tempfile
import unittest
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_compile_store import CompileStore
from qwen_stream_store_export import export_closure


class StreamingExportTests(unittest.TestCase):
    def test_reachable_order_and_original_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'state.sqlite';target=Path(directory)/'program.json'
            with CompileStore(path,('X1',),{}) as store:
                outputs=store.append('stage',ScalarProgram(('X1',),(('X2','R32(X1+1.0)'),('X3','R32(X2*2.0)'),('X4','R32(X1-4.0)')),('X3',)))
                expected=store.program(outputs)
                report=export_closure(path,outputs,target)
            raw=json.loads(target.read_text())
            actual=ScalarProgram(tuple(raw['inputs']),tuple(map(tuple,raw['definitions'])),tuple(raw['outputs'])).validate()
            self.assertEqual(actual,expected);self.assertEqual(report['producers'],2)
            self.assertEqual(len(raw['typedProgram']['definitions']),2)
            self.assertEqual(raw['typedProgram']['definitions'][1]['expression']['args'][0]['args'][0]['kind'],'local')
            self.assertFalse(raw['typedProgram']['finalArtifactAdmitted'])

    def test_unresolved_and_future_dependencies_preserve_existing_export(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'state.sqlite';target=Path(directory)/'program.json'
            target.write_text('preserve')
            with CompileStore(path,('X1',),{}) as store:
                store.append('stage',ScalarProgram(('X1',),(('X2','R32(X1+1.0)'),),('X2',)))
                with self.assertRaises(ValueError):export_closure(path,('X900',),target)
                store.db.execute("UPDATE producers SET expression='R32(X2+1.0)' WHERE id=1");store.db.commit()
                with self.assertRaises(ValueError):export_closure(path,('X2',),target)
            self.assertEqual(target.read_text(),'preserve')


if __name__=='__main__':unittest.main()

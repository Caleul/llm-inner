"""Check resolved-operand optimization through persistent pair composition."""
import json
import tempfile
import unittest
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_compile_store import CompileStore


class StoreNumericPathTests(unittest.TestCase):
    def test_persisted_producers_and_pair_outputs_match_original_path(self):
        program=ScalarProgram(('X1','X2','X3'),(
            ('X4','FMA32(X1,1.0078125,X2)'),
            ('X5','RBF16(X4)'),
            ('X6','Piecewise((Max32(X5,X3),X1<0.0),(R32(X3),True))'),
            ('X7','FMA32(X6,X2,X5)'),
        ),('X7','X5'))
        with tempfile.TemporaryDirectory() as root:
            results=[]
            for optimized in (False,True):
                with CompileStore(Path(root)/str(optimized),program.inputs,{'purpose':'numeric-path-differential'}) as store:
                    store.compiler._resolved_numeric_operands=optimized
                    first=store.append('first',program)
                    second=store.append('second',program,dict(zip(program.inputs,(first[0],first[1],'X3'))))
                    # SQL authoritative JSON and scalar order must match exactly.
                    rows=store.db.execute('SELECT id,expression,structured FROM producers ORDER BY id').fetchall()
                    stages=store.db.execute('SELECT name,signature,outputs FROM stages ORDER BY name').fetchall()
                    events=list(store.pass_events())
                    self.assertTrue(any(e['pass']=='factor-simplify-condition-fixed-point' for e in events))
                    self.assertTrue(all(store.resolved(output) for output in second))
                    results.append((first,second,rows,stages))
            self.assertEqual(results[0],results[1])


if __name__=='__main__':unittest.main()

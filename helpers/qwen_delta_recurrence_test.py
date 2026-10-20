import tempfile
import unittest
from pathlib import Path
from qwen_compile_store import CompileStore
from qwen_delta_recurrence import recurrence


class DeltaRecurrenceTests(unittest.TestCase):
    def test_history_dependency_and_atomic_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            inputs=tuple('X'+str(i+1) for i in range(532))
            with CompileStore(Path(directory)/'state.sqlite',inputs,{'dtype':'F32'}) as store:
                positions=[]
                for t in range(2):
                    x=inputs[t*266:(t+1)*266]
                    positions.append((x[:128],x[128:256],x[256:264],x[264:265],x[265:]))
                outputs=recurrence(store,positions,key_heads=1,value_heads=1,value_width=8)
                count=store.serial
                self.assertEqual(outputs,recurrence(store,positions,key_heads=1,value_heads=1,value_width=8))
                self.assertEqual(count,store.serial)
                functions={'R32':lambda x:x,'RBF16':lambda x:x,'FMA32':lambda a,b,c:a*b+c}
                program=store.program(outputs[-1])
                base=[.01]*532
                initial=program.evaluate(base,functions)
                # The last position must depend on values at the first.
                base[256]=.5
                self.assertNotEqual(initial,program.evaluate(base,functions))
                # First position output cannot depend on later embeddings.
                first=store.program(outputs[0]);before=first.evaluate(base,functions)
                base[266:]=[.9]*266
                self.assertEqual(before,first.evaluate(base,functions))

    def test_unresolved_and_invalid_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            with CompileStore(Path(directory)/'state.sqlite',('X1',),{}) as store:
                for kwargs in ({'key_heads':0},{'value_width':7},{}):
                    with self.assertRaises(ValueError):recurrence(store,(),**kwargs)
                position=(('X99',)*128,('X1',)*128,('X1',)*8,('X1',),('X1',))
                with self.assertRaises(ValueError):recurrence(store,(position,),key_heads=1,value_heads=1,value_width=8)


if __name__=='__main__':unittest.main()

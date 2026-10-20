import tempfile
import unittest
from pathlib import Path
from qwen_compile_store import CompileStore
from qwen_qk_normalization import normalize


class QkNormalizationTests(unittest.TestCase):
    def test_complete_independent_head_dependencies_and_resume(self):
        inputs=tuple('X'+str(i+1) for i in range(512))
        with tempfile.TemporaryDirectory() as directory:
            with CompileStore(Path(directory)/'state.sqlite',inputs,{'dtype':'BF16'}) as store:
                q,k=normalize(store,inputs[:256],inputs[256:],heads=2)
                self.assertEqual((q,k),normalize(store,inputs[:256],inputs[256:],heads=2))
                first=store.program((q[0],));second=store.program((q[128],));key=store.program((k[0],))
                from direct_sympy_scalar import dependencies
                def used(program):
                    return set().union(*(dependencies(text) for _,text in program.definitions),*(dependencies(text) for text in program.outputs))&set(inputs)
                self.assertEqual(used(first),set(inputs[:128]))
                self.assertEqual(used(second),set(inputs[128:256]))
                self.assertEqual(used(key),set(inputs[256:384]))
                self.assertNotEqual(q[0],q[128]);self.assertNotEqual(q[0],k[0])
    def test_geometry_and_fp32_bindings_rejected(self):
        inputs=tuple('X'+str(i+1) for i in range(256))
        with tempfile.TemporaryDirectory() as directory:
            with CompileStore(Path(directory)/'state.sqlite',inputs,{'dtype':'F32'}) as store:
                with self.assertRaises(ValueError):normalize(store,inputs[:128],inputs[128:],heads=1)
                with self.assertRaises(ValueError):normalize(store,inputs[:127],inputs[128:],heads=1)
                with self.assertRaises(ValueError):normalize(store,inputs[:128],inputs[128:],heads=1,epsilon=-1.0)
                self.assertEqual(store.db.execute('SELECT COUNT(*) FROM producers').fetchone()[0],0)


if __name__=='__main__':unittest.main()

"""Atomic complete-adapter RMS persistence; arithmetic is not certified here."""
import sqlite3
import unittest
from types import SimpleNamespace
from qwen_complete_scalar_backend import CompleteScalarBackend,SelectedProjectionInputs
from qwen_structural_inputs import ScalarInputs,EmbeddingRows

class RMSResumeTests(unittest.TestCase):
    def test_terminal_mlp_keeps_original_length_and_last_dependencies(self):
        for positions in (1,2,13):
            backend=object.__new__(CompleteScalarBackend);backend.positions=positions
            events=[]
            residual=tuple((f'residual-{p}-0',f'residual-{p}-1') for p in range(positions))
            def norm(reader,name,rows,**kwargs):
                events.append(('norm',name,len(rows),rows[positions-1]))
                return SelectedProjectionInputs(positions,{positions-1:rows[positions-1]})
            def project(reader,name,rows):
                self.assertEqual(len(rows),positions)
                if positions>1:
                    with self.assertRaises(ValueError):rows[0]
                values=tuple(f'{name}({x})' for x in rows[positions-1])
                events.append(('projection',name,len(rows),rows[positions-1]))
                return values
            backend.rms_last=norm;backend.project_last=project
            backend.swiglu_bf16=lambda gate,up: (tuple(f'swiglu({g},{u})' for g,u in zip(gate[0],up[0])),)
            backend.add_bf16=lambda x,y: (tuple(f'add({a},{b})' for a,b in zip(x[0],y[0])),)
            architecture=SimpleNamespace(epsilon=1e-6,intermediate=2,hidden=2)
            output=backend.terminal_mlp(None,'layer.',residual,architecture)
            self.assertEqual(len(output),positions)
            self.assertEqual([e[1] for e in events if e[0]=='projection'],
                ['layer.mlp.gate_proj.weight','layer.mlp.up_proj.weight','layer.mlp.down_proj.weight'])
            self.assertIn(f'residual-{positions-1}-0',output[positions-1][0])
            if positions>1:
                self.assertNotIn('residual-0-',str(output[positions-1]))
                with self.assertRaises(ValueError):output[0]

    def test_exact_row_reuse_and_changed_weights_rejected(self):
        db=sqlite3.connect(':memory:');db.execute('CREATE TABLE stages(name TEXT PRIMARY KEY,signature TEXT,outputs TEXT)');db.commit()
        store=SimpleNamespace(db=db,serial=10241,resolved=lambda value: value.startswith('X') and int(value[1:])<store.serial)
        backend=CompleteScalarBackend(store,None);backend.positions=2
        calls=[]
        def operation(*args):
            calls.append(args);value='X'+str(store.serial);store.serial+=1;return value
        backend.builder=SimpleNamespace(operation=operation,add=operation,multiply=operation)
        name='norm';reader=SimpleNamespace(tensors={name:(b'\x80\x3f'*5120,0,{'dtype':'BF16','shape':[5120]})},stored=lambda name,index:0x3f80)
        rows=EmbeddingRows(ScalarInputs(1,10240),2,5120)
        selected=backend.rms_last(reader,name,rows,epsilon=1e-6)
        self.assertEqual(len(selected),2)
        self.assertEqual(len(selected[1]),5120)
        with self.assertRaisesRegex(ValueError,"Unselected head row"):_=selected[0]
        self.assertEqual(db.execute("SELECT name FROM stages").fetchall(),[("rms:norm:N2:p1",)])
        self.assertNotIn("X1",[value for call in calls for value in call])
        self.assertIn("X5121",[value for call in calls for value in call])
        first=backend.rms(reader,name,rows,epsilon=1e-6)
        self.assertEqual(first[1],selected[1])
        sparse=SelectedProjectionInputs(2,{1:rows[1]})
        self.assertEqual(backend.rms_last(reader,name,sparse,epsilon=1e-6)[1],selected[1])
        with self.assertRaisesRegex(ValueError,'Unselected head row'):
            backend.rms(reader,name,sparse,epsilon=1e-6)
        count=len(calls);self.assertGreater(count,5120)
        self.assertEqual(first,backend.rms(reader,name,rows,epsilon=1e-6));self.assertEqual(len(calls),count)
        self.assertEqual(db.execute('SELECT COUNT(*) FROM stages').fetchone()[0],2)
        reader.tensors[name]=(b'\x81\x3f'*5120,0,{'dtype':'BF16','shape':[5120]})
        with self.assertRaisesRegex(ValueError,'provenance changed'):backend.rms(reader,name,rows,epsilon=1e-6)
        self.assertEqual(len(calls),count)
        failed='failed_norm';reader.tensors[failed]=reader.tensors[name]
        def fail_weight(name,index):
            if index==1:raise RuntimeError('interrupted row')
            return 0x3f80
        reader.stored=fail_weight
        serial=store.serial
        with self.assertRaisesRegex(RuntimeError,'interrupted row'):
            backend.rms(reader,failed,rows,epsilon=1e-6)
        self.assertEqual(store.serial,serial)
        self.assertEqual(db.execute('SELECT COUNT(*) FROM stages').fetchone()[0],2)
        db.close()

if __name__=='__main__':unittest.main()

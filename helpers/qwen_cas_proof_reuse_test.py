import tempfile,time,json,unittest
from pathlib import Path
from unittest.mock import patch
import sympy as sp
import direct_sympy_strings as strings
from qwen_compile_store import CompileStore
from direct_sympy_strings import syntax

class CasProofReuseTests(unittest.TestCase):
    def test_alpha_reuse_preserves_compiled_producers_and_numeric_proofs(self):
        snapshots=[];timings=[]
        with tempfile.TemporaryDirectory() as directory:
            for enabled in (False,True):
                transform=strings.factored_simplification if enabled else lambda value:sp.factor(sp.simplify(sp.factor(value)))
                strings._factored_simplification_proof.cache_clear()
                with patch.object(strings,'factored_simplification',transform),CompileStore(Path(directory)/str(enabled),('X1','X2'),{}) as store:
                    started=time.monotonic();store.db.execute('BEGIN IMMEDIATE');value='X1'
                    for index in range(96):
                        value=store.intern(syntax(f'R32({value}+X2)'))
                        value=store.intern(syntax(f'FMA32({value},1.0078125,X2)'))
                    store.db.commit();timings.append(time.monotonic()-started)
                    snapshots.append((store.db.execute('SELECT * FROM producers ORDER BY id').fetchall(),list(store.pass_events()),value))
            self.assertEqual(snapshots[0],snapshots[1])
            self.assertGreater(strings._factored_simplification_proof.cache_info().hits,0)
        self.metrics={'baselineSeconds':timings[0],'reusedSeconds':timings[1],'producerAndEventDifferences':0,'scope':'192 producer compiler comparison; not model parity'}
        print(json.dumps(self.metrics))

    def test_domains_branches_and_signed_zero_match_uncached_compiler(self):
        from fractions import Fraction as F
        cases=['3*(2*X1+5*X2)+7*(2*X1+5*X2)',
               'X1-X1','X1*0.0','X1*(-0.0)','R32(X1+X2)',
               'RBF16(FMA32(X1,1.0078125,X2))',
               'Piecewise((X1+X2,X1<0),(X1-X2,True))',
               'Piecewise((R32(X1+X2),X1<0),(R32(X1+X2),True))']
        contexts=[{}, {name:strings.Domain(F(-1),F(1),-4,False) for name in ('X1','X2')},
                  {name:strings.Domain(F(0),F(1),-4,True) for name in ('X1','X2')}]
        for dtype in ('f32','f64'):
            for domains in contexts:
                for expression in cases:
                    results=[]
                    for enabled in (False,True):
                        transform=strings.factored_simplification if enabled else lambda value:sp.factor(sp.simplify(sp.factor(value)))
                        with patch.object(strings,'factored_simplification',transform):
                            compiler=strings.StringCompiler(dtype=dtype)
                            result=compiler.stabilize(expression,domains)
                            results.append((result,compiler.events,compiler.condition_events))
                    self.assertEqual(results[0],results[1],(dtype,domains,expression))

    def test_symbolic_cache_never_reuses_occurrence_numeric_certificates(self):
        from fractions import Fraction as F
        strings._factored_simplification_proof.cache_clear()
        original_certificate=strings.certificate
        with patch.object(strings,'certificate',wraps=original_certificate) as numerical:
            first=strings.StringCompiler(dtype='f64')
            second=strings.StringCompiler(dtype='f32')
            first.stabilize('X1+X2',{'X1':strings.Domain(F(0),F(1),-4,True),
                                      'X2':strings.Domain(F(0),F(1),-4,True)})
            before=numerical.call_count
            second.stabilize('X3+X4',{})
            self.assertGreaterEqual(before,2)
            self.assertGreaterEqual(numerical.call_count-before,2)
            self.assertGreater(strings._factored_simplification_proof.cache_info().hits,0)
            self.assertTrue(any(event[-1]=='IEEE-barrier' for event in second.events))

    def test_distinct_assumptions_and_repeated_symbols_preserved(self):
        x=sp.Symbol('X999');y=sp.Symbol('X4');positive=sp.Symbol('X999',positive=True)
        for value in (x+x*y,positive**2+positive,y-x,x/y):
            self.assertEqual(strings.factored_simplification(value),sp.factor(sp.simplify(sp.factor(value))))

if __name__=='__main__':unittest.main()

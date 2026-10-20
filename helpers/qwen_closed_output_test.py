import tempfile,unittest
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_closed_output import write_closed_outputs
from qwen_final_contract import inspect_source

class ClosedOutputsTests(unittest.TestCase):
 def test_each_output_has_its_own_complete_pruned_closure(self):
  program=ScalarProgram(('X1',),(('X2','X1*2'),('X3','X2+1'),('X4','X1-1')),('X3','X4'))
  with tempfile.TemporaryDirectory() as root:
   path=Path(root)/'outputs.rs';report=write_closed_outputs(path,program);source=path.read_text()
  self.assertEqual(report['localProducersPerOutput'],[2,1])
  self.assertTrue(inspect_source(source)['loopFreeExpressionStructure'])
  second=source.split('pub fn predict_logit1')[1]
  self.assertNotIn('v2',second);self.assertNotIn('v3',second)
  self.assertIn('input[0]',second)
 def test_bounded_compile_cache_does_not_change_independent_code(self):
  program=ScalarProgram(('X1',),(('X2','X1*2'),('X3','X2+1'),('X4','X1-1')),('X3','X4','X3'))
  with tempfile.TemporaryDirectory() as root:
   outputs=[]
   for budget in [0,32,1024]:
    path=Path(root)/str(budget);report=write_closed_outputs(path,program,expression_cache_bytes=budget);outputs.append(path.read_bytes())
    self.assertLessEqual(report['compileTimeExpressionCachePeakTextBytes'],budget)
    self.assertEqual(report['localProducersPerOutput'],[2,1,2])
   self.assertEqual(outputs[0],outputs[1]);self.assertEqual(outputs[0],outputs[2]);self.assertGreater(report['compileTimeExpressionCacheHits'],0)
 def test_unresolved_descriptor_rejected_before_writing(self):
  with tempfile.TemporaryDirectory() as root:
   path=Path(root)/'outputs.rs'
   with self.assertRaises(ValueError):write_closed_outputs(path,ScalarProgram(('X1',),(),('X2',)))
   self.assertFalse(path.exists())
 def test_math_is_incorporated_without_helper_definitions(self):
  program=ScalarProgram(('X1',),(('X2','RBF16(R32(X1*2.0))'),),('X2',))
  with tempfile.TemporaryDirectory() as root:
   path=Path(root)/'outputs.rs';report=write_closed_outputs(path,program,incorporate_math=True);source=path.read_text()
  self.assertTrue(report['mathematicalHelpersIncorporated'])
  self.assertNotIn('fn metal_',source)
  self.assertNotIn('metal_mul(',source)
  self.assertNotIn('metal_bf16(',source)
  self.assertIn('pub fn predict_logit0(input:&[f64])',source)
 def test_failed_emission_preserves_previous_artifact(self):
  program=ScalarProgram(('X1',),(('X2','Uncertified(X1)'),),('X2',))
  with tempfile.TemporaryDirectory() as root:
   path=Path(root)/'outputs.rs';path.write_text('previous candidate')
   with self.assertRaises(ValueError):write_closed_outputs(path,program,incorporate_math=True)
   self.assertEqual(path.read_text(),'previous candidate')
   self.assertEqual(list(Path(root).glob('*.tmp')),[])
 def test_source_fragments_are_compile_time_only_and_preserve_parity(self):
  import subprocess,shutil
  program=ScalarProgram(('X1',),(('X2','RBF16(R32(X1*2.0))'),),('X2',))
  with tempfile.TemporaryDirectory() as root:
   path=Path(root)/'outputs.rs'
   write_closed_outputs(path,program,incorporate_math=True,fragment_math=True)
   with path.open('a') as out:out.write('fn main(){assert_eq!(predict_logit0(&[1.25]).to_bits(),2.5f64.to_bits());}')
   binary=Path(root)/'outputs'
   subprocess.run(['rustc',str(path),'-o',str(binary)],check=True,capture_output=True)
   shutil.rmtree(Path(root)/'outputs.rs.expressions');path.unlink()
   subprocess.run([str(binary)],check=True)
 def test_joint_call_shares_producers_without_equalizing_outputs(self):
  import subprocess
  program=ScalarProgram(('X1',),(('X2','RBF16(R32(X1*2.0))'),('X3','R32(X2+1.0)')),('X2','X3'))
  with tempfile.TemporaryDirectory() as root:
   path=Path(root)/'outputs.rs'
   report=write_closed_outputs(path,program,incorporate_math=True,fragment_math=True,joint_outputs=True)
   self.assertEqual(report['localProducersPerOutput'],[2])
   with path.open('a') as out:out.write('fn main(){assert_eq!(predict_all_logits(&[1.25]),[2.5,3.5]);}')
   binary=Path(root)/'outputs'
   subprocess.run(['rustc',str(path),'-o',str(binary)],check=True,capture_output=True)
   subprocess.run([str(binary)],check=True)
 def test_fixed_storage_has_defined_local_producers_and_no_runtime_dispatch(self):
  import subprocess
  program=ScalarProgram(('X1',),(('X2','RBF16(R32(X1*2.0))'),('X3','R32(X2+1.0)')),('X2','X3'))
  with tempfile.TemporaryDirectory() as root:
   for joint in [False,True]:
    path=Path(root)/('joint.rs' if joint else 'individual.rs')
    report=write_closed_outputs(path,program,incorporate_math=True,fixed_local_storage=True,joint_outputs=joint)
    self.assertTrue(report['fixedLocalStorage'])
    self.assertFalse(report['runtimeGraph'])
    source=path.read_text()
    self.assertNotIn('for ',source);self.assertNotIn('while ',source)
    values='predict_all_logits(&[1.25])' if joint else '[predict_logit0(&[1.25]),predict_logit1(&[1.25])]'
    with path.open('a') as out:out.write('fn main(){assert_eq!('+values+',[2.5,3.5]);}')
    binary=path.with_suffix('')
    subprocess.run(['rustc','--edition=2021','--cap-lints','allow',str(path),'-o',str(binary)],check=True,capture_output=True)
    subprocess.run([str(binary)],check=True)
if __name__=='__main__':unittest.main()

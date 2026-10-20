import copy
from pathlib import Path
import subprocess
import tempfile
import unittest

from qwen_structural_compiler import literal
from qwen_structural_rust import emit


def port(kind,name):return {'kind':kind,'dtype':'f64','name':name}
def add(left,right):return {'kind':'binary','dtype':'f64','operator':'add','args':[left,right]}


class StructuralRustTests(unittest.TestCase):
    def document(self):
        return {'inputs':[{'name':'X1','dtype':'f64'},{'name':'X2','dtype':'f64'}],
            'definitions':[{'name':'X3','expression':add(port('input','X1'),literal(2))},
                           {'name':'X4','expression':add(port('input','X2'),literal(3))}],
            'outputs':[add(port('local','X3'),port('local','X4')),port('local','X3'),literal(-0.0)]}

    def test_actual_joint_and_independent_functions_revisit_and_preserve_zero_bits(self):
        source=emit(self.document())
        self.assertNotIn('v4',source.split('pub fn logit_1')[1].split('pub fn logit_2')[0])
        harness='''fn main(){for input in [[1.0,2.0],[7.0,11.0],[1.0,2.0]]{
            let all=predict_all(&input);assert_eq!(all[0].to_bits(),(input[0]+2.0+input[1]+3.0).to_bits());
            assert_eq!(all[0].to_bits(),logit_0(&input).to_bits());
            assert_eq!(all[1].to_bits(),logit_1(&input).to_bits());
            assert_eq!(all[2].to_bits(),0x8000000000000000u64);
            assert_eq!(all[2].to_bits(),logit_2(&input).to_bits());}}
        '''
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'resolved.rs';path.write_text(source+harness)
            subprocess.run(['rustc','--edition=2021','-O',str(path),'-o',str(root/'resolved')],check=True,capture_output=True)
            subprocess.run([str(root/'resolved')],check=True,capture_output=True)

    def test_unlowered_primitive_future_local_and_external_activation_rejected(self):
        document=self.document()
        bad=copy.deepcopy(document);bad['outputs'][0]={'kind':'numeric','dtype':'f64','operator':'R32','args':[literal(1)]}
        with self.assertRaises(ValueError):emit(bad)
        bad=copy.deepcopy(document);bad['definitions'][0]['expression']=port('local','X4')
        with self.assertRaises(ValueError):emit(bad)
        bad=copy.deepcopy(document);bad['outputs'][0]=port('input','X99')
        with self.assertRaises(ValueError):emit(bad)


if __name__=='__main__':unittest.main()

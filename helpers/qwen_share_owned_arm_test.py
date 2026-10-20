"""Execute independently bound inputs through local shared ARM math regions."""
import json,struct,subprocess,tempfile,unittest
from pathlib import Path
from qwen_share_owned_arm import share


class OwnedArmSharingTest(unittest.TestCase):
    def test_distinct_producers_keep_inputs_outputs_and_signed_zero(self):
        twice='.inst 0xfd4002a0\n.inst 0x1e602800\n.inst 0xfd0002c0'
        negative='.inst 0xfd4002a0\n.inst 0x1e614000\n.inst 0xfd0002c0'
        pieces=[]
        for index,code in enumerate((twice,negative,twice,negative)):
            pieces.append('unsafe{std::arch::asm!('+json.dumps(code)+',in("x21") input.as_ptr().add('+str(index)+'),in("x22") result.as_mut_ptr().add('+str(index)+'),clobber_abi("C"),options(nostack));}')
        source='pub fn predict_vectors(input:&[f64])->Vec<f64>{let mut result=vec![0.0f64;4];'+''.join(pieces)+'result}\nuse std::io::Write;fn main(){for value in predict_vectors(&[1.25,-2.0,3.5,-0.0]){std::io::stdout().write_all(&value.to_le_bytes()).unwrap();}}'
        text,report=share(source)
        self.assertEqual(report['owningInstructionBodies'],2);self.assertEqual(report['producerInvocations'],4)
        self.assertEqual(report['retainedInstructionWords'],6);self.assertEqual(report['originalInstructionWords'],12)
        self.assertNotIn('options(nostack)',text)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);rust=root/'probe.rs';rust.write_text(text);binary=root/'probe'
            subprocess.run(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(binary)],check=True,capture_output=True)
            self.assertEqual(subprocess.check_output([str(binary)]),struct.pack('<4d',2.5,2.0,7.0,0.0))
    def test_noninstruction_payload_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'Exact owned'):share('std::arch::asm!(".inst 0x00000000\\nret");')

if __name__=='__main__':unittest.main()

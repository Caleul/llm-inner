import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from qwen_structural_bf16 import lower_document
from qwen_structural_compiler import bridge, literal, restore
from qwen_structural_compiler import StructuralCompiler
from qwen_structural_rust import emit
from direct_sympy_strings import syntax


def document():
    return {'inputs':[{'name':'X1','dtype':'f64'}],'definitions':[],
        'outputs':[{'kind':'numeric','dtype':'f64','operator':'RBF16',
            'args':[{'kind':'input','dtype':'f64','name':'X1'}]}]}


class LowerBF16Test(unittest.TestCase):
    def test_proof_required_and_pending_boundaries_retained(self):
        with self.assertRaisesRegex(ValueError,'proved F32'):lower_document(document())
        with self.assertRaisesRegex(ValueError,'External'):lower_document(document(),f32_inputs=['X2'])
        source=document()
        source['outputs'][0]['args'][0]={'kind':'numeric','dtype':'f64','operator':'R32',
            'args':[{'kind':'input','dtype':'f64','name':'X1'}]}
        lowered=lower_document(source)
        self.assertEqual(lowered['bf16Lowering']['converted'],1)
        with self.assertRaisesRegex(ValueError,'Unlowered numeric boundary: R32'):emit(lowered)

    def test_actual_rust_joint_and_independent_conversion(self):
        if not shutil.which('rustc'):self.skipTest('Rust compiler unavailable')
        result=lower_document(document(),f32_inputs=['X1'])
        # Both signs, normal/subnormal frontier, BF16 ties on each side,
        # F32 denormals, maximum F32, infinities and multiple NaN payloads.
        cases={0,1,0x7fffff,0x800000,0x7f7fffff,0x7f800000,0x7f800001,0x7fc12345}
        for upper in (0,1,0x7f,0x80,0x81,0x3e80,0x3f7f,0x3f80,0x3f81,0x4000,0x7f7e,0x7f7f):
            for low in (0,1,0x7fff,0x8000,0x8001,0xffff):cases.add((upper<<16)|low)
        cases=sorted(cases|{value|0x80000000 for value in cases})
        inputs=[];expected=[]
        for word in cases:
            value=struct.unpack('>f',struct.pack('>I',word))[0]
            inputs.append(struct.unpack('>Q',struct.pack('>d',value))[0])
            rounded=0x7fc00000 if word&0x7fffffff>0x7f800000 else (word+0x7fff+((word>>16)&1))&0xffff0000
            reference=struct.unpack('>f',struct.pack('>I',rounded))[0]
            expected.append(struct.unpack('>Q',struct.pack('>d',reference))[0])
        source=emit(result)+'\nfn main(){\n'
        for bits,wanted in zip(inputs,expected):
            source+=f'let x=[f64::from_bits({bits}u64)]; assert_eq!(predict_all(&x)[0].to_bits(),{wanted}u64); assert_eq!(logit_0(&x).to_bits(),{wanted}u64);\n'
        source+='}\n'
        with tempfile.TemporaryDirectory(prefix='qwen-bf16-') as folder:
            path=Path(folder);(path/'main.rs').write_text(source)
            built=subprocess.run(['rustc','--edition=2021',str(path/'main.rs'),'-o',str(path/'check')],capture_output=True,text=True)
            self.assertEqual(built.returncode,0,built.stderr)
            checked=subprocess.run([str(path/'check')],capture_output=True,text=True)
            self.assertEqual(checked.returncode,0,checked.stderr)
        self.assertFalse(result['finalArtifactAdmitted'])

    def test_packed_accumulation_uses_existing_four_argument_contract(self):
        expression=restore(syntax('MetalPackedAccumulate(X1,16.0,2.0,X2)'))
        self.assertEqual(len(expression['args']),4)
        bridge(expression)
        expression['args'].append(literal(4.0))
        with self.assertRaisesRegex(ValueError,'signature'):bridge(expression)

    def test_typed_word_guard_survives_incremental_substitution(self):
        source=restore(syntax('U64And(Bits64(X1),9223372036854775807) > 9218868437227405312'))
        result=StructuralCompiler(('X1',)).compile(source)
        self.assertEqual(result['dtype'],'bool')
        self.assertEqual([arg['dtype'] for arg in result['args']],['u64','u64'])

    def test_function_substitution_preserves_unsigned_parameter_type(self):
        function={'parameters':['word'],'body':{'kind':'word','dtype':'u64',
            'operator':'U64And','args':[{'kind':'parameter','dtype':'u64','name':'word'},
                {'kind':'literal','dtype':'u64','value':0x7fffffffffffffff}]}}
        call={'kind':'call','dtype':'u64','name':'magnitude','args':[restore(syntax('Bits64(X1)'))]}
        compiler=StructuralCompiler(('X1',),functions={'magnitude':function})
        result=compiler.compile(call)
        self.assertEqual(result['dtype'],'u64')
        self.assertEqual(result['operator'],'U64And')


if __name__=='__main__':unittest.main()

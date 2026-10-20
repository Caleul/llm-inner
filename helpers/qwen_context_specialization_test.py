"""Execute direct routing, independent closures, input rejection and causal geometry."""
import subprocess,tempfile,unittest
from pathlib import Path
from qwen_context_specialization import Geometry,direct_router


class ContextSpecializationTest(unittest.TestCase):
    def test_context_is_fixed_before_dependency_selection(self):
        geometry=Geometry(3)
        self.assertEqual(geometry.input_coordinates,15360)
        self.assertEqual(geometry.last_position,2)
        self.assertEqual(geometry.causal_keys(1),(0,1))
        with self.assertRaises(ValueError):geometry.causal_keys(3)
        with self.assertRaises(ValueError):Geometry(0)
        with self.assertRaises(ValueError):Geometry(262144)

    def test_compiled_direct_mapping_never_falls_back_or_pads(self):
        source,report=direct_router({n:(f'joint{n}',f'ENTRIES{n}') for n in (1,3,6)},hidden=2,vocabulary=2,maximum=7)
        functions=[]
        for n in (1,3,6):
            expression='+'.join(f'input[{i}]' for i in range(n*2))
            functions.append(f'fn joint{n}(input:&[f32])->Vec<f32>{{assert_eq!(input.len(),{n*2});let value={expression};vec![value,value+1.0]}}')
            for row in (0,1):
                functions.append(f'unsafe extern "C" fn logit{n}_{row}(ptr:*const f32,len:usize)->f32{{assert_eq!(len,{n*2});let input=std::slice::from_raw_parts(ptr,len);({expression})+{row}.0}}')
            functions.append(f'static ENTRIES{n}:[LogitEntry;2]=[logit{n}_0,logit{n}_1];')
        harness=r'''fn main(){for n in [1,3,6]{let x:Vec<f32>=(1..=n*2).map(|v|v as f32).collect();let y=predict_all(&x).unwrap();assert_eq!(y[0],(n*2*(n*2+1)/2) as f32);for row in 0..2{assert_eq!(predict_logit(&x,row).unwrap().to_bits(),y[row].to_bits());}let mut changed=x.clone();changed[0]+=1.0;assert_eq!(predict_all(&changed).unwrap()[0],y[0]+1.0);}assert_eq!(predict_all(&[1.0;4]),Err(ContextError::MissingSpecialization));assert_eq!(predict_all(&[1.0;3]),Err(ContextError::InvalidEmbeddings));assert_eq!(predict_all(&[]),Err(ContextError::InvalidEmbeddings));assert_eq!(predict_all(&[1.0;14]),Err(ContextError::InvalidEmbeddings));assert_eq!(predict_logit(&[1.0;2],2),Err(ContextError::InvalidLogit));}'''
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);rust=root/'router.rs';rust.write_text(source+''.join(functions)+harness);binary=root/'router'
            subprocess.run(['rustc','--edition=2021','-O',str(rust),'-o',str(binary)],check=True,capture_output=True)
            subprocess.run([str(binary)],check=True,capture_output=True)
        self.assertFalse(report['fullDomainBound'])
        self.assertFalse(report['absentEmbeddingPadding'])

    def test_binding_validation_rejects_absent_lengths_and_symbol_injection(self):
        with self.assertRaises(ValueError):direct_router({262144:('joint','ENTRIES')})
        with self.assertRaises(ValueError):direct_router({1:('joint;panic!()','ENTRIES')})


if __name__=='__main__':unittest.main()

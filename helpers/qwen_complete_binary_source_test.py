import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from qwen_complete_binary_source import digest,emit_lines,write
from qwen_compile_chat_template import compile_rust


class CompleteBinarySourceTests(unittest.TestCase):
    def test_all_fixed_entries_and_direct_routes_execute_from_embeddings(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);records={}
            for n in (1,2):
                library=root/f'N{n}.archive';library.write_bytes(bytes([n]));records[n]={'library':library}
            # This is a transport/ABI test, never a numerical model reference.
            transport='#![allow(non_snake_case)]\nfn evaluate_owned(input:&[f32],library:&\'static [u8],kernel:&str,count:usize)->Vec<f32>{assert_eq!(input.len(),library[0] as usize);let row=if kernel.ends_with("_all"){10.0}else{kernel.rsplit(\'_\').next().unwrap().parse::<f32>().unwrap()};vec![input.iter().sum::<f32>()+row;count]}'
            frontend,_=compile_rust('{{ messages[0].content|trim }}{% if enable_thinking %}<think>{% endif %}',thinking=True)
            source='\n'.join(emit_lines(records,hidden=1,vocabulary=2,context=3,transport=transport,frontend_source=frontend))
            source+='\nfn main(){assert_eq!(render_prompt(" oi ").unwrap(),"oi<think>");assert_eq!(predict_all(&[2.0]).unwrap(),vec![12.0,12.0]);assert_eq!(predict_logit(&[2.0,3.0],1).unwrap(),6.0);assert_eq!(logit_N2_0(&[2.0,3.0]),5.0);assert_eq!(predict_all(&[]),Err(InputError::InvalidEmbeddings));assert_eq!(predict_all(&[1.0,2.0,3.0]),Err(InputError::InvalidEmbeddings));assert_eq!(predict_logit(&[1.0],2),Err(InputError::InvalidLogit));}'
            file=root/'owner.rs';file.write_text(source);binary=root/'owner'
            subprocess.run(['rustc','--edition=2021',str(file),'-o',str(binary)],check=True,capture_output=True)
            subprocess.run([str(binary)],check=True,capture_output=True)
            self.assertEqual(source.count('pub fn logit_N'),4)
            self.assertNotIn('newLibraryWithSource',source)

    def test_identical_archive_bytes_embedded_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);first=root/'first';second=root/'second'
            first.write_bytes(b'identical');second.write_bytes(b'identical')
            source='\n'.join(emit_lines({1:{'library':first},2:{'library':second}},hidden=1,vocabulary=2,context=3,transport=''))
            self.assertEqual(source.count('include_bytes!'),1)
            self.assertIn('static LIBRARY_N2:&[u8]=LIBRARY_N1;',source)
            self.assertIn('qwen_N2_logit_1',source)

    def test_missing_context_rejected_before_source_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);output=root/'owner.rs'
            with self.assertRaisesRegex(ValueError,'N=1 missing'):
                write(root,output,hidden=5120,vocabulary=248320,context=262144,checkpoint_sha256='test',generation_options={})
            self.assertFalse(output.exists())

    def test_shared_constant_owner_runs_embedding_only_entries(self):
        import struct
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);constants=root/'constants.bin';constants.write_bytes(struct.pack('<f',3.0))
            records={}
            for n in (1,2):
                archive=root/f'N{n}.archive';archive.write_bytes(bytes([n]));records[n]={'library':archive}
            transport="#![allow(non_snake_case)]\nfn evaluate_owned_with_constants(input:&[f32],_:&'static [u8],_:&str,count:usize,constants:&'static [u8])->Vec<f32>{let weight=f32::from_le_bytes(constants.try_into().unwrap());vec![input.iter().sum::<f32>()*weight;count]}"
            source='\n'.join(emit_lines(records,hidden=1,vocabulary=2,context=3,transport=transport,constant_buffer=constants))
            self.assertEqual(source.count('static COMPILED_CONSTANTS:'),1)
            source+='\nfn main(){assert_eq!(predict_all(&[2.0]).unwrap(),vec![6.0,6.0]);assert_eq!(logit_N2_1(&[2.0,3.0]),15.0);}'
            path=root/'owner.rs';path.write_text(source);binary=root/'owner'
            subprocess.run(['rustc','--edition=2021',str(path),'-o',str(binary)],check=True,capture_output=True)
            subprocess.run([str(binary)],check=True,capture_output=True)

    def test_complete_provenance_and_library_hash_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);output=root/'owner.rs';options={'seed':42}
            for n in (1,2):
                folder=root/f'N{n}';folder.mkdir();library=folder/'complete-model.archive';library.write_bytes(bytes([n]))
                report={'compiledFunctionNamesReadBack':True,'threadsPerThreadgroup':32,'simdWidth':32,'nativeLibraryCompiled':True,'fixedContext':n,'originalInputs':n,'logits':2,'independentFunctions':2,'compiledEntryCount':3,'checkpointConfigSha256':'fixture','generationOptions':options,'automaticWholeClosureCompilation':True,'librarySha256':digest(library)}
                (folder/'native-library-report.json').write_text(json.dumps(report))
            report=write(root,output,hidden=1,vocabulary=2,context=3,checkpoint_sha256='fixture',generation_options=options)
            self.assertEqual(report['independentFunctions'],4)
            self.assertFalse(report['singleCompleteBinaryGenerated'])
            self.assertFalse(report['wholeModelParity'])
            report_path=root/'N2/native-library-report.json'
            good=json.loads(report_path.read_text())
            for key,value in (('simdWidth',16),('threadsPerThreadgroup',1),('compiledFunctionNamesReadBack',False)):
                rejected=dict(good);rejected[key]=value;report_path.write_text(json.dumps(rejected))
                with self.assertRaisesRegex(ValueError,'compatible complete-closure provenance'):
                    write(root,root/'unsafe.rs',hidden=1,vocabulary=2,context=3,checkpoint_sha256='fixture',generation_options=options)
                self.assertFalse((root/'unsafe.rs').exists())
            report_path.write_text(json.dumps(good))
            (root/'N2/complete-model.archive').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'identity changed'):
                write(root,root/'changed.rs',hidden=1,vocabulary=2,context=3,checkpoint_sha256='fixture',generation_options=options)


if __name__=='__main__':unittest.main()

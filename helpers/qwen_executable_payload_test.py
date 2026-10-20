import hashlib,json,subprocess,tempfile,unittest
from pathlib import Path
from qwen_executable_payload import layout,incorporate,append,reuse_payload


class ExecutablePayloadTests(unittest.TestCase):
    def test_owned_binary_survives_removal_of_compile_time_leaves(self):
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary);raw=p/'coeff.bin';raw.write_bytes(bytes([17,231]))
            assembly=p/'leaf.s';assembly.write_text('.incbin '+json.dumps(str(raw))+'\n')
            sha=hashlib.sha256(raw.read_bytes()).hexdigest()
            records,size=layout({'leaves':[{'object':str(p/'leaf.o'),'bytes':2,'sourceSha256':sha,'pointerSymbol':'qwenptr_probe'}]})
            text='pub fn predict_prefix(input:&[f64])->Vec<f32>{unsafe{let coeff1_bytes:*const u8;std::arch::asm!("adrp {ptr},_qwenptr_probe@PAGE","ldr {ptr},[{ptr},_qwenptr_probe@PAGEOFF]",ptr=out(reg) coeff1_bytes,options(nostack,readonly,preserves_flags));vec![*coeff1_bytes as f32+input[0] as f32,*coeff1_bytes.add(1) as f32]}}\nfn main(){println!("{:?}",predict_prefix(&[2.0]));}'
            text,count=incorporate(text,records,size);self.assertEqual(count,1)
            source=p/'probe.rs';source.write_text(text);binary=p/'probe'
            subprocess.run(['rustc','--edition=2021',str(source),'-o',str(binary)],check=True,capture_output=True)
            report=append(binary,records,size);self.assertEqual(report['payloadFileOffset']%16384,0)
            (p/'emission.json').write_text(json.dumps({'ownExecutablePayload':report}))
            cloned=p/'cloned';cloned.write_bytes(binary.read_bytes()[:report['payloadFileOffset']])
            reuse_payload(cloned,records,size,binary)
            raw.unlink();assembly.unlink();source.unlink()
            self.assertEqual(subprocess.check_output([str(binary)],text=True).strip(),'[19.0, 231.0]')
            binary.unlink()
            self.assertEqual(subprocess.check_output([str(cloned)],text=True).strip(),'[19.0, 231.0]')

    def test_f32_entry_and_sparse_clone_remain_self_contained(self):
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary);raw=p/'coeff.bin';raw.write_bytes(bytes([17,231]));assembly=p/'leaf.s';assembly.write_text('.incbin '+json.dumps(str(raw))+'\n')
            records,size=layout({'leaves':[{'object':str(p/'leaf.o'),'bytes':2,'sourceSha256':hashlib.sha256(raw.read_bytes()).hexdigest(),'pointerSymbol':'qwenptr_probe'}]})
            text='pub fn predict_vectors(input:&[f32])->Vec<f32>{unsafe{let coeff1_bytes:*const u8;std::arch::asm!("adrp {ptr},_qwenptr_probe@PAGE","ldr {ptr},[{ptr},_qwenptr_probe@PAGEOFF]",ptr=out(reg) coeff1_bytes,options(nostack,readonly,preserves_flags));vec![*coeff1_bytes as f32+input[0]]}}fn main(){println!("{:?}",predict_vectors(&[2.0]));}'
            text,_=incorporate(text,records,size,entry_function='predict_vectors',input_dtype='f32')
            source=p/'probe.rs';source.write_text(text);binary=p/'base';subprocess.run(['rustc','--edition=2021',str(source),'-o',str(binary)],check=True,capture_output=True)
            code=binary.read_bytes();binary.write_bytes(code+bytes(1024*1024));report=append(binary,records,size);(p/'emission.json').write_text(json.dumps({'ownExecutablePayload':report}))
            cloned=p/'clone';cloned.write_bytes(code);cloned.chmod(0o755);result=reuse_payload(cloned,records,size,binary,sparse_padding=True)
            self.assertTrue(result['sparseCodePadding'])
            with cloned.open('rb') as f:f.seek(len(code));self.assertEqual(f.read(report['payloadFileOffset']-len(code)),bytes(report['payloadFileOffset']-len(code)))
            binary.unlink();raw.unlink();assembly.unlink();source.unlink()
            self.assertEqual(subprocess.check_output([str(cloned)],text=True).strip(),'[19.0]')

    def test_changed_constant_rejected_before_admission(self):
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary);raw=p/'raw';raw.write_bytes(b'ab');binary=p/'binary';binary.write_bytes(b'prefix')
            record={'path':str(raw),'bytes':2,'payloadOffset':0,'sourceSha256':hashlib.sha256(b'cd').hexdigest()}
            with self.assertRaisesRegex(ValueError,'changed'):append(binary,[record],16384)

    def test_scalar_entry_owns_its_embedded_coefficient(self):
        with tempfile.TemporaryDirectory() as temporary:
            p=Path(temporary);raw=p/'coeff.bin';raw.write_bytes(bytes([17,231]))
            assembly=p/'leaf.s';assembly.write_text('.incbin '+json.dumps(str(raw))+'\n')
            records,size=layout({'leaves':[{'object':str(p/'leaf.o'),'bytes':2,'sourceSha256':hashlib.sha256(raw.read_bytes()).hexdigest(),'pointerSymbol':'qwenptr_probe'}]})
            text='pub fn qwen_logit_77(input:&[f64])->f32{unsafe{let coeff1_bytes:*const u8;std::arch::asm!("adrp {ptr},_qwenptr_probe@PAGE","ldr {ptr},[{ptr},_qwenptr_probe@PAGEOFF]",ptr=out(reg) coeff1_bytes,options(nostack,readonly,preserves_flags));*coeff1_bytes.add(1) as f32+input[0] as f32}}\nfn main(){println!("{}",qwen_logit_77(&[2.0]));}'
            text,_=incorporate(text,records,size,entry_function='qwen_logit_77',scalar_output=True)
            source=p/'scalar.rs';source.write_text(text);binary=p/'scalar'
            subprocess.run(['rustc','--edition=2021',str(source),'-o',str(binary)],check=True,capture_output=True)
            append(binary,records,size);raw.unlink();assembly.unlink();source.unlink()
            self.assertEqual(subprocess.check_output([str(binary)],text=True).strip(),'233')


if __name__=='__main__':unittest.main()

"""Compile final checkpoint RMS and every248320 LM-head coordinate.

Component input is the complete last decoder hidden vector. This only becomes
an embedding-only function after incorporation of the entire decoder closure.
"""
import argparse,hashlib,json
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_arm_closed_output import write_arm_outputs
from qwen_embedded_projection import emit
from qwen_embedding_input import entry
from qwen_metal_unrolled_qmv import source as projection_source
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_rms_checkpoint import pin_gamma
from qwen_self_contained_run import timed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','norm','archive_compiler','output'):p.add_argument(key,type=Path)
    p.add_argument('--emit-only',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    raw=json.loads(a.norm.read_text());program=ScalarProgram(tuple(raw['inputs']),tuple(map(tuple,raw['definitions'])),tuple(raw['outputs'])).validate()
    report={'scope':'Final RMS and every248320 LM-head row from last hidden vector, one position; component only','wholeModelAdmitted':False,'inputCoordinates':5120,'outputCoordinates':248320,'checkpointConfigSha256':hashlib.sha256((a.checkpoint/'config.json').read_bytes()).hexdigest()}
    with QwenQ4Checkpoint(a.checkpoint) as reader:
        c=reader.config['text_config']
        if (c['hidden_size'],c['vocab_size'],c['rms_norm_eps'])!=(5120,248320,1e-6) or c['tie_word_embeddings']:raise ValueError('Actual untied complete output head required')
        program,report['baseGammaCertificate']=pin_gamma(program,reader,'language_model.model.layers.0.input_layernorm.weight');program,report['inputGammaCertificate']=pin_gamma(program,reader,'language_model.model.norm.weight',retarget=True)
        norm=a.output/'norm.rs';report['normEmission']=write_arm_outputs(norm,program,joint=True,hardware_boundaries=True,code_blob=True)
        cpu=norm.read_text();begin=cpu.index('{',cpu.index('pub fn predict_all_logits'));cpu=cpu[begin+1:cpu.rfind('}')]
        body=entry(5120)+'let result={'+cpu+'};let normalized=['+','.join(f'result[{i}] as f32' for i in range(5120))+'];\n'
        folder=a.output/'lm-head';folder.mkdir();metal=folder/'projection.metal';archive=folder/'projection.archive';metal.write_text(projection_source(5120,248320))
        _,metrics=timed([str(a.archive_compiler.resolve()),str(metal),str(archive),'qwen_fixed_qmv','qwen.final.lm_head'],stderr_path=folder/'archive.log',timeout=300)
        declarations,gpu,report['projection']=emit(reader,'language_model.lm_head.weight',archive,folder,5120,248320,cache_constants=True);report['projection']['compileArchive']=metrics
        body+='let outputs=unsafe{let input=&normalized[..];'+gpu+'};outputs'
    source=declarations+'pub fn predict_final_outputs(input:&[f64])->Vec<f32>{assert_eq!(input.len(),5120);'+body+'}\n'
    source+='use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%(5120*4),0);for row in b.chunks_exact(5120*4){let input:Vec<f64>=row.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap()) as f64).collect();let output=predict_final_outputs(&input);let mut out=Vec::new();for v in output{out.extend_from_slice(&v.to_le_bytes());}std::io::stdout().write_all(&out).unwrap();}}'
    rust=a.output/'final-outputs.rs';rust.write_text(source);report['sourceSha256']=hashlib.sha256(source.encode()).hexdigest()
    if not a.emit_only:_,report['compile']=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(a.output/'final-outputs')],stderr_path=a.output/'compile.log',timeout=1800)
    report['status']='emitted' if a.emit_only else 'compiled';(a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()

"""Emit all24 query and4 key RMS heads of an actual full-attention layer."""
import argparse,hashlib,json
from pathlib import Path
from qwen_arm_store_output import write_arm_store_output
from qwen_compile_store import CompileStore
from qwen_head_rms import normalize
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_self_contained_run import timed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint','output'):p.add_argument(key,type=Path)
    p.add_argument('--layer',type=int,default=3);p.add_argument('--emit-only',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    inputs=tuple(f'X{i+1}' for i in range(7168));database=a.output/'compiler.sqlite';provenance={'dtype':'BF16','configSha256':hashlib.sha256((a.checkpoint/'config.json').read_bytes()).hexdigest(),'layer':a.layer,'generatorSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with QwenQ4Checkpoint(a.checkpoint) as reader,CompileStore(database,inputs,provenance) as store:
        c=reader.config['text_config']
        if (c['num_attention_heads'],c['num_key_value_heads'],c['head_dim'])!=(24,4,256) or (a.layer+1)%c['full_attention_interval']:raise ValueError('Actual full-attention geometry required')
        prefix=f'language_model.model.layers.{a.layer}.self_attn.'
        outputs=normalize(store,reader,prefix+'q_norm.weight',inputs[:6144],heads=24)+normalize(store,reader,prefix+'k_norm.weight',inputs[6144:],heads=4)
    rust=a.output/'head-norm.rs';report=write_arm_store_output(rust,database,outputs)
    source=rust.read_text()+'\nuse std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%(7168*4),0);for row in b.chunks_exact(7168*4){let input:Vec<f64>=row.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap()) as f64).collect();let output=predict_all_logits(&input);let mut out=Vec::new();for v in output{out.extend_from_slice(&(v as f32).to_le_bytes());}std::io::stdout().write_all(&out).unwrap();}}'
    rust.write_text(source);report.update(scope='All24 query and4 key RMS heads, component only, one position',wholeModelAdmitted=False,layer=a.layer,sourceSha256=hashlib.sha256(source.encode()).hexdigest())
    if not a.emit_only:_,report['compile']=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(a.output/'head-norm')],stderr_path=a.output/'compile.log',timeout=900)
    (a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()

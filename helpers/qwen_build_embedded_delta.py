"""Emit source-free compiled Metal recurrence with local chronological state."""
import argparse,hashlib,json
from pathlib import Path
from qwen_compiled_metal_exp import source
from qwen_metal_unrolled_delta import source as delta_source
from qwen_self_contained_run import timed


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive_compiler',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--positions',type=int,default=4);p.add_argument('--key-heads',type=int,default=16);p.add_argument('--value-heads',type=int,default=48);p.add_argument('--value-width',type=int,default=128)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    metal=a.output/'delta.metal';metal.write_text(delta_source(a.positions,key_heads=a.key_heads,value_heads=a.value_heads,value_width=a.value_width))
    archive=a.output/'delta.archive';_,compile_archive=timed([str(a.archive_compiler.resolve()),str(metal),str(archive),'qwen_fixed_delta','qwen.fixed.delta'],stderr_path=a.output/'archive.log',timeout=300)
    size=a.positions*(a.key_heads*256+a.value_heads*a.value_width+2*a.value_heads)
    outputs=a.value_heads*a.value_width*(a.positions+128)
    text=source(archive,cache_pipeline=True).replace('v_Expfloat32float32','qwen_fixed_delta')
    text=text[:text.index('\nfn main()')]
    text=text.replace('unsafe fn evaluate(input:&[f32])->Vec<f32>','unsafe fn predict_delta(input:&[f32])->Vec<f32>')
    text=text.replace('    if input.is_empty(){return Vec::new();}',f'    assert_eq!(input.len(),{size});')
    text=text.replace('let outgoing=send_length(device,sel("newBufferWithLength:options:"),bytes,0);',f'let outgoing=send_length(device,sel("newBufferWithLength:options:"),{outputs}*4,0);')
    begin=text.index('    send_set_bytes(encoder');end=text.index('    send_dispatch(encoder',begin);text=text[:begin]+text[end:]
    text=text.replace('width:input.len()',f'width:{a.value_heads*a.value_width}*32').replace('width:256','width:32')
    text=text.replace('as *const f32,input.len()',f'as *const f32,{outputs}')
    text+=f'\nfn main(){{let mut bytes=Vec::new();std::io::stdin().read_to_end(&mut bytes).unwrap();assert_eq!(bytes.len()%({size}*4),0);for row in bytes.chunks_exact({size}*4){{let input:Vec<f32>=row.chunks_exact(4).map(|x|f32::from_le_bytes(x.try_into().unwrap())).collect();let output=unsafe{{predict_delta(&input)}};let mut words=Vec::new();for x in output{{words.extend_from_slice(&x.to_le_bytes());}}std::io::stdout().write_all(&words).unwrap();}}}}'
    rust=a.output/'delta.rs';rust.write_text(text)
    _,compile_report=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(a.output/'delta')],stderr_path=a.output/'compile.log',timeout=900)
    report={'scope':'Complete specified q/k/v/g/beta recurrence component; not original embedding closure','wholeModelAdmitted':False,'positions':a.positions,'keyHeads':a.key_heads,'valueHeads':a.value_heads,'valueWidth':a.value_width,
        'inputCoordinates':size,'outputCoordinates':outputs,'runtimeShaderCompilation':False,'persistentActivationCache':False,'stateInitializedFromZeroWithinEveryCall':True,
        'compiledArchiveSha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'compileArchive':compile_archive,'compile':compile_report}
    (a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

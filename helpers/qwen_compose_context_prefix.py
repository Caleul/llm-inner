"""Close ordered context decoder bodies in one original embedding function."""
import argparse
import json
import re
from pathlib import Path
from qwen_self_contained_run import digest,timed


def component(folder,index):
    meta=json.loads((folder/'result.json').read_text());source=(folder/'context.rs').read_text()
    if not meta['completeLayer'] or meta['divergences'] or meta['layerIndex']!=index:
        raise ValueError('Complete validated ordered decoder component required')
    if digest(folder/'context.rs')!=meta['sourceSha256']:raise ValueError('Saved decoder source changed')
    allowed=set()
    def hashes(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if key.lower().endswith('sha256') and isinstance(item,str):allowed.add(item)
                hashes(item)
        elif isinstance(value,list):
            for item in value:hashes(item)
    hashes(meta)
    for literal in set(re.findall(r'include_bytes!\(("(?:[^"\\]|\\.)*")\)',source)):
        if digest(Path(json.loads(literal))) not in allowed:raise ValueError('Unverified or changed incorporated leaf')
    marker='pub fn predict_vectors(input:&[f32])->Vec<f32>{'
    harness='use std::io::{Read,Write};fn main()'
    if source.count(marker)!=1 or source.count(harness)!=1:raise ValueError('One complete owning context function required')
    start=source.index(marker);end=source.index(harness)
    body=source[start+len(marker):end].strip()
    if not body.endswith('}'):raise ValueError('Complete owning body required')
    return source[:start],body[:-1],meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path);p.add_argument('layers',nargs='+',type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    declarations=None;positions=None;config=None;parts=[];records=[]
    for index,folder in enumerate(a.layers):
        decl,body,meta=component(folder,index)
        if declarations is not None and decl!=declarations:raise ValueError('Framework ABI differs')
        if positions is not None and meta['positions']!=positions:raise ValueError('Context geometry differs')
        if config is not None and meta['checkpointConfigSha256']!=config:raise ValueError('Checkpoint differs')
        declarations=decl;positions=meta['positions'];config=meta['checkpointConfigSha256']
        if index:parts.append('let next_output={let input=&stage_output[..];'+body+'};drop(stage_output);let stage_output=next_output;')
        else:parts.append('let stage_output={'+body+'};')
        records.append({'layerIndex':index,'sourceSha256':meta['sourceSha256'],'componentResultSha256':digest(folder/'result.json')})
    count=positions*5120
    source=declarations+f'pub fn predict_vectors(input:&[f32])->Vec<f32>{{assert_eq!(input.len(),{count});'+''.join(parts)+'stage_output}\n'
    source+=f'use std::io::{{Read,Write}};fn main(){{let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%({count}*4),0);for tile in b.chunks_exact({count}*4){{let input:Vec<f32>=tile.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap())).collect();let started=std::time::Instant::now();let result=predict_vectors(&input);eprintln!("{{{{\\\"forwardSeconds\\\":{{}}}}}}",started.elapsed().as_secs_f64());for v in result{{std::io::stdout().write_all(&v.to_le_bytes()).unwrap();}}}}}}'
    rust=a.output/'context.rs';rust.write_text(source)
    _,compile_metrics=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(a.output/'context')],stderr_path=a.output/'compile.log',timeout=1800)
    report={'scope':'Ordered complete context decoder prefix from original embeddings; remaining layers/logits excluded','wholeModelAdmitted':False,'positions':positions,'prefixLayers':len(records),'layers':records,'checkpointConfigSha256':config,'sourceSha256':digest(rust),'binarySha256':digest(a.output/'context'),'binaryBytes':(a.output/'context').stat().st_size,'compile':compile_metrics,'runtimeGenericLayerLoop':False,'foreignModelFunctionCalls':False,'persistentActivationCache':False}
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()

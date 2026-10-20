"""Emit one original-embedding scalar logit function with its entire decoder body.

The joint inference function is incorporated as source, never called. This
first independently executable function is not admission of every logit or
the complete context domain.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tree_sitter import Language,Parser
import tree_sitter_rust
from qwen_compose_decoder_prefix import audit_calls
from qwen_metal_unrolled_qmv import source
from qwen_self_contained_run import timed,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','archive_compiler','output'):p.add_argument(name,type=Path)
    p.add_argument('--row',type=int,required=True);a=p.parse_args()
    if not 0<=a.row<248320:raise ValueError('Actual vocabulary logit coordinate required')
    meta=json.loads((a.source/'emission.json').read_text());raw=(a.source/'prefix.rs').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=meta['sourceSha256'] or meta['outputCoordinates']!=248320:
        raise ValueError('Verified complete original-embedding source required')
    if len(meta['nativeConstants']['leaves'])!=1491:raise ValueError('All497 projection producers required')
    a.output.mkdir(parents=True,exist_ok=True)
    metal=a.output/'selected-row.metal';archive=a.output/'selected-row.archive';metal.write_text(source(5120,1))
    _,archive_metrics=timed([str(a.archive_compiler.resolve()),str(metal.resolve()),str(archive.resolve()),'qwen_fixed_qmv',f'independent-logit-{a.row}'],stderr_path=a.output/'archive.log')
    text=raw.decode();start=text.rfind('let outputs=unsafe{let input=&normalized[..];')
    end=text.index('\nuse std::io::{Read,Write};fn main()',start)
    final=text[start:end]
    import re
    libraries=list(re.finditer(r'let library_bytes=include_bytes!\(("[^"\n]+")\);',final))
    if len(libraries)!=1 or 'string("qwen_fixed_qmv")' not in final:
        raise ValueError('Exactly one complete final projection body required')
    final=final.replace(libraries[0].group(),f'let library_bytes=include_bytes!({json.dumps(str(archive.resolve()))});',1)
    replacements={
        '248320*4,0)':'1*4,0)',
        'Size{width:248320*32,height:1,depth:1},Size{width:32,height:1,depth:1}':'Size{width:1*32,height:1,depth:1},Size{width:32,height:1,depth:1}',
        'as *const f32,248320)':'as *const f32,1)',
        'coeff1,0,1)':f'coeff1,{a.row*2560},1)',
        'coeff2,0,2)':f'coeff2,{a.row*160},2)',
        'coeff3,0,3)':f'coeff3,{a.row*160},3)',
        'stage_output}':'stage_output[0]}',
    }
    for old,new in replacements.items():
        if final.count(old)!=1:raise ValueError('Ambiguous or missing final logit producer: '+old)
        final=final.replace(old,new,1)
    name=f'qwen_logit_{a.row}'
    owner='pub fn predict_prefix(input:&[f64])->Vec<f32>{'
    replacement=f'pub fn {name}(input:&[f64])->f32'+'{'
    if text.count(owner)!=1:raise ValueError('Exactly one owning original-embedding function required')
    text=(text[:start]+final).replace(owner,replacement,1)
    encoded=text.encode();tree=Parser(Language(tree_sitter_rust.language())).parse(encoded)
    if tree.root_node.has_error:raise ValueError('Malformed independent mathematical body')
    funcs=[n for n in tree.root_node.children if n.type=='function_item' and encoded[n.child_by_field_name('name').start_byte:n.child_by_field_name('name').end_byte].decode()==name]
    if len(funcs)!=1:raise ValueError('Exactly one independent scalar function required')
    audit_calls(encoded,funcs[0].child_by_field_name('body'))
    if 'predict_prefix' in text:raise ValueError('Joint model function must not be retained or called')
    text+=f'\nuse std::io::{{Read,Write}};fn main(){{let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%(5120*4),0);for row in b.chunks_exact(5120*4){{let input:Vec<f64>=row.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap()) as f64).collect();let output={name}(&input);let mut out=Vec::new();out.extend_from_slice(&output.to_le_bytes());std::io::stdout().write_all(&out).unwrap();}}}}'
    (a.output/'prefix.rs').write_text(text)
    meta.update(sourceSha256=hashlib.sha256(text.encode()).hexdigest(),entryFunction=name,scalarOutput=True,outputCoordinates=1,selectedLogitIndices=[a.row],status='emitted-only',wholeModelAdmitted=False,
        scope=f'All64 decoder layers from original embeddings to independently executable scalar logit{a.row}, one position; all individual logits and whole context not admitted',
        independentLogitEmission={'sourceSha256Before':hashlib.sha256(raw).hexdigest(),'originalEmbeddingsOnly':True,'jointModelFunctionCalled':False,'otherFunctionActivationsRequired':False,'finalWeightByteOffset':a.row*2560,'finalScaleAndBiasByteOffset':a.row*160,'compiledArchiveSha256':digest(archive),'archiveCompilation':archive_metrics})
    (a.output/'emission.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps({'status':'emitted-only','entryFunction':name,'selectedLogitIndices':[a.row]}))


if __name__=='__main__':main()

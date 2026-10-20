"""Replace all fixed T1 projections with input-factored, independent row groups."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from tree_sitter import Language,Parser
import tree_sitter_rust
from qwen_compose_decoder_prefix import audit_calls
from qwen_metal_grouped_qmv import source
from qwen_metal_unrolled_qmv import source as old_source
from qwen_self_contained_run import timed,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source','archive_compiler','output'):p.add_argument(key,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((a.source/'emission.json').read_text());raw=(a.source/'prefix.rs').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=metadata['sourceSha256']:raise ValueError('Owning source changed')
    text=raw.decode();includes=list(re.finditer(r'let library_bytes=include_bytes!\(("[^"\n]+")\);',text));changes=[];geometries={}
    for i,m in enumerate(includes):
        end=includes[i+1].start() if i+1<len(includes) else len(text)
        fragment=text[m.start():end]
        if 'string("qwen_fixed_qmv")' not in fragment:continue
        dispatch=re.findall(r'Size\{width:(\d+)\*32,height:1,depth:1\},Size\{width:32,height:1,depth:1\}',fragment)
        coeff=re.findall(r'let coeff1=send_bytes\(device,sel\("newBufferWithBytes:length:options:"\),coeff1_bytes as \*const c_void,(\d+),0\)',fragment)
        if len(dispatch)!=1 or len(coeff)!=1:raise ValueError('Complete fixed projection ownership required')
        rows=int(dispatch[0]);weight_bytes=int(coeff[0])
        if weight_bytes*2%rows:raise ValueError('Q4 coefficient width is not integral')
        width=weight_bytes*2//rows
        for j in (2,3):
            expected=f'let coeff{j}=send_bytes(device,sel("newBufferWithBytes:length:options:"),coeff{j}_bytes as *const c_void,{rows*width//32},0)'
            if expected not in fragment:raise ValueError('Complete group64 BF16 scale/bias geometry required')
        old_archive=Path(json.loads(m[1]));key=(width,rows)
        if key not in geometries:
            folder=a.output/f'projection-{width}-{rows}';folder.mkdir(exist_ok=True)
            metal=folder/'projection.metal';archive=folder/'projection.archive';shader=source(width,rows);metal.write_text(shader)
            _,compile_metrics=timed([str(a.archive_compiler.resolve()),str(metal.resolve()),str(archive.resolve()),'qwen_fixed_qmv',f'fixed-grouped-{width}-{rows}'],stderr_path=folder/'compile.log',timeout=600)
            geometries[key]={'width':width,'rows':rows,'archive':str(archive.resolve()),'archiveSha256':digest(archive),'sourceSha256':digest(metal),'compile':compile_metrics,'oldThreads':rows*32,'groupedThreads':rows*8,
                'oldTextualF32BoundariesPerOutput':old_source(width,rows).count('>0x7f800000u'),
                'groupedTextualF32BoundariesPerOutput':shader.count('>0x7f800000u')/4,
                'countScope':'Generated fixed source boundary producers per output; not hardware operation count or measured speedup'}
            print(json.dumps({'compiledGeometry':[width,rows],'distinctGeometries':len(geometries)}),flush=True)
        old_grid=f'Size{{width:{rows}*32,height:1,depth:1}},Size{{width:32,height:1,depth:1}}'
        new_grid=f'Size{{width:{rows//8}*64,height:1,depth:1}},Size{{width:64,height:1,depth:1}}'
        replacement=fragment.replace(m.group(),f'let library_bytes=include_bytes!({json.dumps(geometries[key]["archive"])});',1).replace(old_grid,new_grid,1)
        changes.append((m.start(),end,replacement,{'width':width,'rows':rows,'originalArchiveSha256':digest(old_archive),'replacementArchiveSha256':geometries[key]['archiveSha256']}))
    expected=len(metadata['nativeConstants']['leaves'])//3
    if len(changes)!=expected or len(changes)!=497:raise ValueError('Every one of the497 actual checkpoint projections must be retargeted')
    for begin,end,replacement,_ in reversed(changes):text=text[:begin]+replacement+text[end:]
    encoded=text.encode();tree=Parser(Language(tree_sitter_rust.language())).parse(encoded)
    if tree.root_node.has_error:raise ValueError('Malformed owning mathematical function')
    functions=[n for n in tree.root_node.children if n.type=='function_item' and encoded[n.child_by_field_name('name').start_byte:n.child_by_field_name('name').end_byte]==b'predict_prefix']
    if len(functions)!=1:raise ValueError('Exactly one original-embedding owning function required')
    audit_calls(encoded,functions[0].child_by_field_name('body'))
    (a.output/'prefix.rs').write_bytes(encoded)
    metadata.update(sourceSha256=hashlib.sha256(encoded).hexdigest(),status='emitted-only',wholeModelAdmitted=False,
        groupedProjectionRetarget={'sourceSha256Before':hashlib.sha256(raw).hexdigest(),'projections':len(changes),'geometryCount':len(geometries),'geometries':list(geometries.values()),'coefficientBindings':[c[3] for c in changes],
            'inputFactorizationWithinEachCall':True,'outputsShareNoAccumulator':True,'persistentActivationCache':False,'numericalOrderChanged':False,'parityAdmission':'Requires executable full-model replay; component/source evidence is insufficient'})
    (a.output/'emission.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'status':'emitted-only','projections':len(changes),'geometryCount':len(geometries)}))


if __name__=='__main__':main()

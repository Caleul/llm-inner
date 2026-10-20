"""Retarget all sixteen full-attention RMS bodies to native64-thread order.

Projection archives and immutable coefficients are reused unchanged. The
replacement bodies are incorporated into the same owning math function.
"""
import argparse,hashlib,json,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tree_sitter import Language,Parser
import tree_sitter_rust
from qwen_compose_decoder_prefix import audit_calls


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source','checkpoint','output'):p.add_argument(name,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((a.source/'emission.json').read_text());raw=(a.source/'prefix.rs').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=metadata['sourceSha256']:raise ValueError('Owning source changed')
    if metadata['checkpointConfigSha256']!=hashlib.sha256((a.checkpoint/'config.json').read_bytes()).hexdigest():raise ValueError('Different checkpoint configuration')
    parser=Parser(Language(tree_sitter_rust.language()));tree=parser.parse(raw)
    pending=[tree.root_node];nodes=[]
    while pending:
        node=pending.pop();pending.extend(node.children)
        if node.type=='let_declaration':
            pattern=node.child_by_field_name('pattern')
            if pattern is not None and raw[pattern.start_byte:pattern.end_byte]==b'head_output':nodes.append(node)
    nodes.sort(key=lambda node:node.start_byte)
    if len(nodes)!=16:raise ValueError('All sixteen original full-attention heads required')
    def build(layer):
        folder=a.output/f'layer{layer:04d}';folder.mkdir(exist_ok=True)
        with (folder/'build.log').open('w') as log:
            subprocess.run([sys.executable,str(Path(__file__).with_name('qwen_build_attention_head_norm.py')),str(a.checkpoint),str(folder),'--layer',str(layer),'--emit-only'],stdout=log,stderr=subprocess.STDOUT,check=True)
        emitted=(folder/'head-norm.rs').read_bytes();worker_parser=Parser(Language(tree_sitter_rust.language()));t=worker_parser.parse(emitted)
        function=next(n for n in t.root_node.children if n.type=='function_item' and emitted[n.child_by_field_name('name').start_byte:n.child_by_field_name('name').end_byte]==b'predict_all_logits')
        body=function.child_by_field_name('body');audit_calls(emitted,body)
        text=emitted[body.start_byte+1:body.end_byte-1].decode()
        text=text.replace('let mut slots=[std::mem::MaybeUninit::<f64>::uninit();7169];','let mut slots=vec![std::mem::MaybeUninit::<f64>::uninit();7169];').replace('let mut result=[0.0f64;7168];','let mut result=vec![0.0f64;7168];')
        return layer,text,json.loads((folder/'emission.json').read_text())
    # Parser instances are per build worker; parsing here follows completion.
    with ThreadPoolExecutor(max_workers=4) as workers:replacements=list(workers.map(build,range(3,64,4)))
    for node,(layer,body,record) in reversed(list(zip(nodes,replacements))):
        replacement=('let head_output={let input=&head_input[..];'+body+'};').encode()
        raw=raw[:node.start_byte]+replacement+raw[node.end_byte:]
    tree=parser.parse(raw)
    if tree.root_node.has_error:raise ValueError('Malformed retargeted source')
    function=next(n for n in tree.root_node.children if n.type=='function_item' and raw[n.child_by_field_name('name').start_byte:n.child_by_field_name('name').end_byte]==b'predict_prefix')
    audit_calls(raw,function.child_by_field_name('body'))
    (a.output/'prefix.rs').write_bytes(raw)
    metadata.update(sourceSha256=hashlib.sha256(raw).hexdigest(),status='emitted',wholeModelAdmitted=False,attentionHeadSchedule={'threads':64,'readsPerThread':4,'simdGroups':2,'layers':[layer for layer,_,_ in replacements],'emissions':[record for _,_,record in replacements]})
    (a.output/'emission.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'status':'emitted','layers':16,'sourceBytes':len(raw)}))


if __name__=='__main__':main()

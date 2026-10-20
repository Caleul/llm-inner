"""Relink retained fixed-context compiler objects using streaming entry emission."""
import argparse,json
from pathlib import Path
from tree_sitter import Language,Parser
import tree_sitter_rust
from qwen_self_contained_run import digest,timed
from qwen_multi_entry_math import incorporate_contexts_stream
from qwen_inline_stage_compilation import audit_file
from qwen_audit_independent_entries import audit as audit_entries
from qwen_executable_payload import layout
from qwen_context_payload import finish
from qwen_compact_assembly_literals import compact


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('candidate',type=Path);p.add_argument('base',type=Path);a=p.parse_args();folder=a.candidate;path=folder/'emission.json';m=json.loads(path.read_text());source=folder/'context.rs';binary=folder/'context'
    if m['status'] not in ('emitted-unvalidated','compile-or-audit-failed','streaming-link-pending') or digest(source)!=m['sourceSha256']:raise ValueError('Pinned retained compilation required')
    bindings=m['routing']['boundLengths'];arguments=json.loads((folder/'retained-link-arguments.json').read_text());primary=[i for i,v in enumerate(arguments) if v.endswith('-cgu.0.rcgu.o')]
    if len(primary)!=1 or any(not Path(v).exists() for v in arguments if v.endswith('.o')):raise ValueError('Every retained object required')
    assembly=source.with_suffix('.s');lowered=source.with_name('context-entries.s');obj=lowered.with_suffix('.o')
    m.update(status='streaming-link-pending',retainedCompilerObjectSha256=digest(Path(arguments[primary[0]])))
    path.write_text(json.dumps(m,indent=2)+'\n')
    lowering=incorporate_contexts_stream(assembly,lowered,bindings);m['entryLowering']=lowering
    compacted=source.with_name('context-entries-compact.s');m['assemblyLiterals']=compact(lowered,compacted,folder/'embedded-assembly-literals.bin')
    _,metrics=timed(['clang','-c',str(compacted),'-o',str(obj)],stderr_path=folder/'entry-assembly.log',timeout=1800);m['entryAssembly']=metrics
    arguments[primary[0]]=str(obj)
    _,metrics=timed(['cc',*arguments],stderr_path=folder/'streaming-link.log',timeout=900);m['streamingLink']=metrics
    raw=source.read_bytes();tree=Parser(Language(tree_sitter_rust.language())).parse(raw);texts={}
    for node in tree.root_node.named_children:
        if node.type=='mod_item':
            name=node.child_by_field_name('name');label=raw[name.start_byte:name.end_byte].decode()
            if label.startswith('fixed_n'):
                body=node.child_by_field_name('body');texts[int(label.removeprefix('fixed_n'))]=raw[body.start_byte+1:body.end_byte-1].decode()
    if sorted(texts)!=bindings:raise ValueError('Every linked fixed context source required')
    m['stageEliminationPerLength']={str(n):audit_file(assembly,65,source=text) for n,text in texts.items()}
    m['entryMachineAuditPerLength']={str(n):audit_entries(binary,namespace=f'qwen_n{n}') for n in bindings}
    base_meta=json.loads((a.base.parent/'emission.json').read_text())
    if base_meta['checkpointConfigSha256']!=m['checkpointConfigSha256']:raise ValueError('Owning checkpoint changed')
    records,size=layout(base_meta['nativeConstants']);m.update(status='compiled-unvalidated',ownExecutablePayload=finish(binary,records,size,a.base),binarySha256=digest(binary));path.write_text(json.dumps(m,indent=2)+'\n');print(json.dumps({'status':m['status'],'lengths':bindings,'entryAssembly':m['entryAssembly'],'link':m['streamingLink']}))

if __name__=='__main__':main()

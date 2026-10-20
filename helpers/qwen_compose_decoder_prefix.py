"""Incorporate complete ordered decoder bodies into one input-only function.

Each child's mathematical body is inserted, not called. Only original
embeddings enter the resulting public function; all inter-layer producers
belong to the same invocation. This is an explicitly bounded context prefix
component until all layers and final logits are included and validated.
"""
import argparse,hashlib,json,re
from pathlib import Path
from tree_sitter import Language,Parser
import tree_sitter_rust
from qwen_self_contained_run import timed


_ALLOWED_DIRECT_CALLS=frozenset(('MTLCreateSystemDefaultDevice','class','dispatch_data_create','dispatch_release','sel','send0','send1','send_buffer','send_bytes','send_dispatch','send_length','send_library_bytes','send_pipeline','string','error_text','send_status'))
_ALLOWED_SCOPED_CALLS=frozenset(('f32::from_bits','std::mem::MaybeUninit::<f64>::uninit','std::ptr::null_mut','std::slice::from_raw_parts','std::sync::OnceLock::new','Vec::with_capacity'))
_ALLOWED_METHODS=frozenset(('to_bits','wrapping_add','as_ptr','as_mut_ptr','len','to_vec','get_or_init','is_null','extend_from_slice'))


def audit_calls(raw,body):
    """Allow only the fixed framework ABI and local bit/memory operations."""
    pending=[body]
    while pending:
        node=pending.pop();pending.extend(node.children)
        if node.type=='macro_invocation':
            macro=node.child_by_field_name('macro');name=raw[macro.start_byte:macro.end_byte].decode()
            if name not in ('assert','assert_eq','vec','include_bytes','core::arch::asm','std::arch::asm'):raise ValueError('Foreign macro in child body: '+name)
            if name in ('assert','assert_eq','vec'):
                tokens=next(n for n in node.children if n.type=='token_tree');args=raw[tokens.start_byte+1:tokens.end_byte-1]
                expression=b'fn audit(){let _='+ (b'['+args+b']' if name=='vec' else b'('+args+b')') +b';}'
                nested=Parser(Language(tree_sitter_rust.language())).parse(expression)
                if nested.root_node.has_error:raise ValueError('Unverified macro expressions')
                audit_calls(expression,nested.root_node)
        if node.type!='call_expression':continue
        callee=node.child_by_field_name('function')
        if callee.type=='field_expression':
            field=callee.child_by_field_name('field');name=raw[field.start_byte:field.end_byte].decode()
            allowed=name in _ALLOWED_METHODS
        else:
            name=raw[callee.start_byte:callee.end_byte].decode()
            allowed=name in (_ALLOWED_DIRECT_CALLS if callee.type=='identifier' else _ALLOWED_SCOPED_CALLS)
        if not allowed:raise ValueError('Foreign or unverified function call in child body: '+name[:120])


def component(folder,index):
    folder=Path(folder);metadata=json.loads((folder/'emission.json').read_text());path=folder/'linear-inputs.rs';raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=metadata['sourceSha256']:raise ValueError('Component source changed after emission')
    if metadata['outputCoordinates']!=5120 or 'mlp' not in metadata:raise ValueError('Complete decoder layer required')
    tensor=metadata['inputGammaCertificate']['tensor'];match=re.fullmatch(r'language_model\.model\.layers\.(\d+)\.input_layernorm\.weight',tensor)
    if match is None or int(match[1])!=index or metadata.get('layerIndex',index)!=index:raise ValueError('Decoder bodies must be complete and in exact original layer order')
    tree=Parser(Language(tree_sitter_rust.language())).parse(raw)
    if tree.root_node.has_error:raise ValueError('Malformed emitted Rust cannot form a prefix')
    functions=[n for n in tree.root_node.children if n.type=='function_item' and raw[n.child_by_field_name('name').start_byte:n.child_by_field_name('name').end_byte]==b'predict_linear_inputs']
    if len(functions)!=1:raise ValueError('Exactly one owning mathematical body required')
    node=functions[0];body=node.child_by_field_name('body');text=raw[body.start_byte+1:body.end_byte-1].decode()
    audit_calls(raw,body)
    declarations=raw[:node.start_byte].decode().replace('#[inline(never)]\n','')
    return declarations,text,metadata


def compact_local_math(body,output):
    from qwen_arm_residual import emit as emit_residual
    changes=[]
    from qwen_embedding_input import entry
    from qwen_arm_embedding_input import emit as emit_entry
    old_entry=entry(5120)
    if old_entry in body:
        if body.count(old_entry)!=1:raise ValueError('Ambiguous embedding conversion')
        replacement,record=emit_entry(Path(output)/'embedding-input',heap=True)
        body=body.replace(old_entry,replacement);changes.append(record)
    if 'let residual_saved:u64;' in body:
        begin=body.index('let residual_saved:u64;');end=body.index('let post_input=',begin)
        replacement,record=emit_residual(Path(output)/'residual',5120,'input','outputs','residual',left_f64=True)
        body=body[:begin]+replacement+body[end:];changes.append(record)
    if 'let final_saved:u64;' in body:
        begin=body.index('let final_saved:u64;');tail='unsafe{core::arch::asm!("msr fpcr,{saved}",saved=in(reg) final_saved);}'
        end=body.index(tail,begin)+len(tail)
        replacement,record=emit_residual(Path(output)/'final-residual',5120,'residual','mlp_down','final_residual')
        body=body[:begin]+replacement+'let outputs=final_residual.to_vec();'+body[end:];changes.append(record)
    old='let swiglu_input=['+','.join(f'mlp_{name}[{i}]' for name in ('gate','up') for i in range(17408))+'];'
    if old in body:
        if body.count(old)!=1:raise ValueError('Ambiguous local MLP copy producer')
        body=body.replace(old,'let mut swiglu_input=Vec::with_capacity(34816);swiglu_input.extend_from_slice(&mlp_gate);swiglu_input.extend_from_slice(&mlp_up);')
        changes.append({'localCopyCoordinates':34816,'mathChanged':False})
    if 'let gate_saved:u64;' in body:
        from qwen_arm_gated_product import emit as emit_gate
        begin=body.index('let gate_saved:u64;');tail='unsafe{core::arch::asm!("msr fpcr,{saved}",saved=in(reg) gate_saved);}'
        end=body.index(tail,begin)+len(tail);replacement,record=emit_gate(Path(output)/'gated-product')
        body=body[:begin]+replacement+body[end:];changes.append(record)
    from qwen_arm_local_copy import emit as emit_copy
    copies=(('normalized','result','F64','F32',5120),('post_input','residual','F32','F64',5120),('post_values','post_norm','F64','F32',5120),('qkv_input','projected_qkv','F32','F64',10240),('projected_qkv','normalized_qkv','F64','F32',10240),('attention_input','attention_values','F32','F64',6144))
    for target,source,source_dtype,dtype,width in copies:
        old='let '+target+'=['+','.join(f'{source}[{i}] as {dtype.lower()}' for i in range(width))+'];'
        if old in body:
            if body.count(old)!=1:raise ValueError('Ambiguous typed copy producer')
            replacement,record=emit_copy(Path(output)/('copy-'+target),[(source,source_dtype,0,width)],target,dtype=dtype)
            body=body.replace(old,replacement);changes.append(record)
    head='let head_input=['+','.join([f'projected_q[{h*512+i}] as f64' for h in range(24) for i in range(256)]+[f'projected_k[{i}] as f64' for i in range(1024)])+'];'
    if head in body:
        replacement,record=emit_copy(Path(output)/'copy-head-input',[('projected_q','F32',h*512,256) for h in range(24)]+[('projected_k','F32',0,1024)],'head_input',dtype='F64');body=body.replace(head,replacement);changes.append(record)
    attention='let mut attention_input=vec!['+','.join(f'head_output[{i}] as f32' for i in range(7168))+'];attention_input.extend_from_slice(&projected_v);'
    if attention in body:
        replacement,record=emit_copy(Path(output)/'copy-attention-input',[('head_output','F64',0,7168),('projected_v','F32',0,1024)],'attention_input');body=body.replace(attention,replacement);changes.append(record)
    gate='let mut gate_input=vec!['+','.join(f'projected_q[{h*512+256+i}]' for h in range(24) for i in range(256))+'];gate_input.extend_from_slice(&attention_output);'
    if gate in body:
        replacement,record=emit_copy(Path(output)/'copy-attention-gate',[('projected_q','F32',h*512+256,256) for h in range(24)]+[('attention_output','F32',0,6144)],'gate_input');body=body.replace(gate,replacement);changes.append(record)
    delta='let delta_input=['+','.join([f'projected_qkv[{i}]' for i in range(10240)]+[f'decay[{i}]' for i in range(48)]+[f'gate_products[{i+48}] as f32' for i in range(48)])+'];'
    if delta in body:
        replacement,record=emit_copy(Path(output)/'copy-delta-input',[('projected_qkv','F32',0,10240),('decay','F32',0,48),('gate_products','F64',48,48)],'delta_input')
        body=body.replace(delta,replacement);changes.append(record)
    body=re.sub(r'let mut (slots)=\[std::mem::MaybeUninit::<f64>::uninit\(\);(\d+)\];',lambda m:f'let mut {m[1]}=vec![std::mem::MaybeUninit::<f64>::uninit();{m[2]}];',body)
    body=re.sub(r'let mut (result|residual|final_residual)=\[0\.0(f32|f64);(\d+)\];',lambda m:f'let mut {m[1]}=vec![0.0{m[2]};{m[3]}];',body)
    encoded=('pub fn audit(input:&[f64])->Vec<f32>{'+body+'}').encode()
    tree=Parser(Language(tree_sitter_rust.language())).parse(encoded)
    if tree.root_node.has_error:raise ValueError('Malformed incorporated local math')
    audit_calls(encoded,tree.root_node)
    return body,changes


def final_component(folder):
    folder=Path(folder);metadata=json.loads((folder/'emission.json').read_text());raw=(folder/'final-outputs.rs').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=metadata['sourceSha256']:raise ValueError('Final output source changed after emission')
    if metadata['inputCoordinates']!=5120 or metadata['outputCoordinates']!=248320 or metadata['inputGammaCertificate']['tensor']!='language_model.model.norm.weight' or metadata['projection']['tensor']!='language_model.lm_head.weight':raise ValueError('Complete actual final normalization/head required')
    tree=Parser(Language(tree_sitter_rust.language())).parse(raw)
    if tree.root_node.has_error:raise ValueError('Malformed final output source')
    functions=[n for n in tree.root_node.children if n.type=='function_item' and raw[n.child_by_field_name('name').start_byte:n.child_by_field_name('name').end_byte]==b'predict_final_outputs']
    if len(functions)!=1:raise ValueError('One final owning mathematical body required')
    node=functions[0];body=node.child_by_field_name('body');audit_calls(raw,body)
    return raw[:node.start_byte].decode().replace('#[inline(never)]\n',''),raw[body.start_byte+1:body.end_byte-1].decode(),metadata


def cache_command_queues(body):
    creation='let queue=send0(device,sel("newCommandQueue"));'
    count=body.count(creation)
    if not count or body.count('[incoming,outgoing,queue]')!=count:raise ValueError('Complete immutable queue ownership/release sites required')
    replacement='static COMMAND_QUEUE:std::sync::OnceLock<usize>=std::sync::OnceLock::new();let queue=*COMMAND_QUEUE.get_or_init(||{let queue=send0(device,sel("newCommandQueue"));assert!(!queue.is_null());queue as usize}) as Id;'
    body=body.replace(creation,replacement).replace('[incoming,outgoing,queue]','[incoming,outgoing]')
    return body,{'cachedCommandQueues':count,'persistentActivationCache':False,'cacheContents':'Immutable system queue handles only; all per-call buffers and command buffers remain transient'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('layers',type=Path,nargs='+');p.add_argument('--emit-only',action='store_true');p.add_argument('--compact-local-math',action='store_true');p.add_argument('--cache-command-queues',action='store_true');p.add_argument('--native-constants',action='store_true');p.add_argument('--final-output',type=Path);p.add_argument('--reuse-native-constants',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    parts=[];declarations=None;config_hash=None;records=[];native=None;link_objects=[]
    if a.native_constants:
        from qwen_native_constants import NativeConstants
        native=NativeConstants(a.output/'native-constants',reuse=a.reuse_native_constants)
    for i,folder in enumerate(a.layers):
        decl,body,metadata=component(folder,i)
        compact=[]
        if a.compact_local_math:body,compact=compact_local_math(body,a.output/f'layer{i}')
        if a.cache_command_queues:
            body,queues=cache_command_queues(body);compact.append(queues)
        if native is not None:body=native.incorporate(body)
        if declarations is not None and decl!=declarations:raise ValueError('Incompatible framework ABI declarations')
        if config_hash is not None and config_hash!=metadata['checkpointConfigSha256']:raise ValueError('Decoder checkpoints differ')
        declarations=decl;config_hash=metadata['checkpointConfigSha256'];records.append({'compactLocalMath':compact,'layer':i,'sourceSha256':metadata['sourceSha256'],'emissionSha256':hashlib.sha256((folder/'emission.json').read_bytes()).hexdigest()})
        if i:
            if a.compact_local_math:
                from qwen_arm_local_copy import emit as emit_copy
                copy,record=emit_copy(a.output/f'layer{i}'/'stage-input',[('stage_output','F32',0,5120)],'stage_input',dtype='F64');parts.append(copy);records[-1]['compactLocalMath'].append(record)
            else:parts.append('let stage_input=['+','.join(f'stage_output[{j}] as f64' for j in range(5120))+'];\n')
            parts.append('let stage_output={let input=&stage_input[..];'+body+'};\n')
        else:parts.append('let stage_output={'+body+'};\n')
    final_record=None
    if a.final_output:
        decl,body,metadata=final_component(a.final_output)
        if decl!=declarations or metadata['checkpointConfigSha256']!=config_hash:raise ValueError('Incompatible final output checkpoint/framework')
        compact=[]
        if a.compact_local_math:body,compact=compact_local_math(body,a.output/'final-output')
        if a.cache_command_queues:body,queues=cache_command_queues(body);compact.append(queues)
        if native is not None:body=native.incorporate(body)
        if a.compact_local_math:
            from qwen_arm_local_copy import emit as emit_copy
            copy,record=emit_copy(a.output/'final-output'/'stage-input',[('stage_output','F32',0,5120)],'stage_input',dtype='F64');parts.append(copy);compact.append(record)
        else:parts.append('let stage_input=['+','.join(f'stage_output[{j}] as f64' for j in range(5120))+'];\n')
        parts.append('let stage_output={let input=&stage_input[..];'+body+'};\n');final_record={'sourceSha256':metadata['sourceSha256'],'compactLocalMath':compact}
    text=declarations+'#[inline(never)]\npub fn predict_prefix(input:&[f64])->Vec<f32>{assert_eq!(input.len(),5120);\n'+''.join(parts)+'stage_output}\n'
    text+='use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();assert_eq!(b.len()%(5120*4),0);for row in b.chunks_exact(5120*4){let input:Vec<f64>=row.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap()) as f64).collect();let output=predict_prefix(&input);let mut out=Vec::new();for v in output{out.extend_from_slice(&v.to_le_bytes());}std::io::stdout().write_all(&out).unwrap();}}'
    rust=a.output/'prefix.rs';rust.write_text(text);report={'scope':f'Original embedding closure through first{len(a.layers)} complete decoder layers, one position; excludes remaining layers/final logits','wholeModelAdmitted':False,'outputCoordinates':5120,'inputCoordinates':5120,'layers':records,'checkpointConfigSha256':config_hash,'sourceSha256':hashlib.sha256(rust.read_bytes()).hexdigest(),'foreignModelFunctionCalls':False,'runtimeGenericLayerLoop':False,'persistentActivationCache':False}
    if final_record is not None:report.update(scope=f'Original embedding closure through first{len(a.layers)} complete decoder layers and all248320 final outputs, one position; full context and individual logit functions not admitted',outputCoordinates=248320,finalOutput=final_record)
    if native is not None:
        link_objects,report['nativeConstants']=native.finish()
    link_flags=[]
    if link_objects:
        filelist=a.output/'native-objects.filelist';filelist.write_text('\n'.join(link_objects)+'\n');link_flags=['-C','link-arg=-Wl,-filelist,'+str(filelist.resolve())]
    if not a.emit_only:
        try:_,report['compile']=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(a.output/'prefix')]+link_flags,stderr_path=a.output/'compile.log',timeout=1800)
        except Exception as failure:
            report.update(status='compilation failed',compile=getattr(failure,'metrics',None),error=str(failure));(a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n');raise
    report['status']='emitted' if a.emit_only else 'compiled';(a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

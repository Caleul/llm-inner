"""Temporary compiler functions must disappear from final inference assembly."""
import re


def definition(index,body):
    if not isinstance(index,int) or not 0<=index<=64:raise ValueError('Fixed compiler stage required')
    return f'#[inline(always)]fn __qwen_compile_stage_{index}(input:&[f32],own_payload:usize)->Vec<f32>{{'+body+'}\n'


def initializer_certificate(source,stages):
    from tree_sitter import Language,Parser
    import tree_sitter_rust
    raw=source.encode();tree=Parser(Language(tree_sitter_rust.language())).parse(raw)
    if tree.root_node.has_error:raise ValueError('Complete compiler source required')
    functions=[];closures=0
    allowed={'MTLCreateSystemDefaultDevice','dispatch_data_create','dispatch_release','std::ptr::null_mut','send_library_bytes','send1','send_pipeline','send_bytes','send_own_nocopy','send0','sel','string','error_text'}
    for node in tree.root_node.named_children:
        if node.type!='function_item':continue
        name=node.child_by_field_name('name');text=raw[name.start_byte:name.end_byte].decode()
        if not text.startswith('__qwen_compile_stage_'):continue
        functions.append(int(text.removeprefix('__qwen_compile_stage_')));stack=[node]
        while stack:
            item=stack.pop();stack.extend(item.named_children)
            if item.type!='closure_expression':continue
            parent=item.parent
            if parent.type!='arguments' or parent.parent.type!='call_expression':raise ValueError('Only immutable system initializer closures allowed')
            call=parent.parent.child_by_field_name('function');receiver=raw[call.start_byte:call.end_byte].decode()
            weight_cache=re.fullmatch(r'crate::OWN_WEIGHT_BUFFERS\[(\d+)\]\.get_or_init',receiver)
            if receiver not in ('CONSTANTS.get_or_init','PIPELINE.get_or_init','COMMAND_QUEUE.get_or_init') and weight_cache is None:raise ValueError('Only immutable system handle initialization allowed: '+receiver)
            weight_captures=set()
            if weight_cache:
                ancestor=item.parent
                while ancestor is not None and ancestor.type!='closure_expression':ancestor=ancestor.parent
                if ancestor is None:raise ValueError('Weight cache must be owned by immutable CONSTANTS initialization')
                parent_call=ancestor.parent.parent.child_by_field_name('function')
                if raw[parent_call.start_byte:parent_call.end_byte]!=b'CONSTANTS.get_or_init':raise ValueError('Only coefficient initialization can share immutable buffers')
                outer=raw[ancestor.start_byte:ancestor.end_byte].decode()
                for pointer in re.findall(r'\bcoeff[123]_bytes\b',raw[item.start_byte:item.end_byte].decode()):
                    if len(re.findall(r'let '+pointer+r'=\(own_payload\+\d+\) as \*const u8;',outer))!=1:raise ValueError('Shared coefficient capture must be a literal owning-ROM pointer')
                    weight_captures.add(pointer)
                if not weight_captures:raise ValueError('Actual incorporated coefficient required for shared weight cache')
            body=raw[item.start_byte:item.end_byte].decode()
            code=re.sub(r'"(?:[^"\\]|\\.)*"','""',body)
            if re.search(r'\b(?:input|stage_output|attention_values|incoming|outgoing|f32|f64|send_dispatch|send_buffer|copy_nonoverlapping)\b',code):raise ValueError('Activation or inference mathematics in initializer closure')
            inner=[item]
            nodes=[];locals=set()
            while inner:
                child=inner.pop();inner.extend(child.named_children)
                nodes.append(child)
                if child.type=='let_declaration':
                    pattern=child.child_by_field_name('pattern');pending=[pattern]
                    while pending:
                        binding=pending.pop();pending.extend(binding.named_children)
                        if binding.type=='identifier':locals.add(raw[binding.start_byte:binding.end_byte].decode())
                if child.type!='call_expression':continue
                function=child.child_by_field_name('function');callee=raw[function.start_byte:function.end_byte].decode()
                if callee not in allowed and not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*\.(?:as_ptr|len|is_null)',callee) and not re.fullmatch(r'crate::OWN_WEIGHT_BUFFERS\[\d+\]\.get_or_init',callee):raise ValueError('Unexpected initializer operation: '+callee)
            globals=allowed|{'std','ptr','null_mut','assert','assert_eq','include_bytes','is_null','as_ptr','len','OWN_WEIGHT_BUFFERS','get_or_init'}
            captures={'device'} if receiver=='COMMAND_QUEUE.get_or_init' else {'own_payload'} if receiver=='CONSTANTS.get_or_init' else set()
            if weight_cache:captures={'device'}|weight_captures
            for child in nodes:
                if child.type!='identifier':continue
                identifier=raw[child.start_byte:child.end_byte].decode()
                if identifier not in locals|globals|captures:raise ValueError('Unproved initializer capture: '+identifier)
            closures+=1
    if sorted(functions)!=list(range(stages)):raise ValueError('Complete ordered compiler stages required')
    return {'approvedImmutableInitializerClosures':closures,'initializerActivationDependencies':False,'initializerMathematicalProducers':False,'freeCapturesRestrictedToImmutablePayloadAndSystemDevice':True}


def _audit_lines(lines,stages,*,source=None):
    if not isinstance(stages,int) or stages<1:raise ValueError('Complete compiler stage count required')
    # Match the exact Rust stage function, not its immutable cache data or
    # compiler-generated system-initialization closure names.
    leaked=[]
    closures=False
    for line in lines:
        if '__qwen_compile_stage_' not in line:continue
        closures|='$u7b$$u7b$closure$u7d$$u7d$' in line
        exact=re.search(r'__qwen_compile_stage_\d+(?:17h[0-9a-f]+E)?(?:\s|:|$)',line)
        if exact and (line.rstrip().endswith(':') or re.match(r'\s*(?:b|bl|blr|br|call|jmp)\s',line)):
            leaked.append(line)
    if leaked:raise ValueError('Intermediate inference calls survived compiler inlining: '+repr(leaked[:3]))
    if closures and source is None:raise ValueError('Source certificate required for system initializer closures')
    initialization=initializer_certificate(source,stages) if source is not None else None
    return {'compileTimeStages':stages,'intermediateStageDefinitionsInFinalAssembly':0,'intermediateStageTransfersInFinalAssembly':0,'runtimeStageExecutor':False,'immutableSystemInitialization':initialization,'scope':'Final assembly stage-elimination certificate; numerical parity remains separately required'}


def audit(assembly,stages,*,source=None):
    return _audit_lines(assembly.splitlines(),stages,source=source)


def audit_file(path,stages,*,source=None):
    import gzip
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt') as stream:return _audit_lines(stream,stages,source=source)

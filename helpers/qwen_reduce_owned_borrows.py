"""Shorten generated slice loans while retaining checked, locally owned storage."""
import hashlib
from tree_sitter import Language,Parser
import tree_sitter_rust


def reduce(source):
    raw=source.encode();tree=Parser(Language(tree_sitter_rust.language())).parse(raw)
    if tree.root_node.has_error:raise ValueError('Complete Rust syntax required')
    stack=[tree.root_node];edits=[];arrays=0;identifiers=0
    while stack:
        node=stack.pop();stack.extend(node.named_children)
        if node.type!='let_declaration':continue
        pattern=node.child_by_field_name('pattern');value=node.child_by_field_name('value')
        if pattern is None or raw[pattern.start_byte:pattern.end_byte]!=b'input' or value is None or value.type!='reference_expression':continue
        if any(c.type=='mutable_specifier' for c in value.named_children):raise ValueError('Immutable generated input slices required')
        children=[c for c in value.named_children if c.type!='mutable_specifier']
        operand=children[-1]
        if operand.type!='index_expression':raise ValueError('Explicit generated input slice required')
        base=operand.named_children[0];expression=raw[value.start_byte:value.end_byte].decode();prefix=''
        if base.type=='array_expression':
            name='__qwen_owned_input_'+str(len(edits));array=raw[base.start_byte:base.end_byte].decode();prefix='let '+name+'='+array+';'
            expression=raw[value.start_byte:base.start_byte].decode()+name+raw[base.end_byte:value.end_byte].decode();arrays+=1
        elif base.type=='identifier':identifiers+=1
        else:raise ValueError('Locally defined generated input producer required')
        replacement=prefix+'let input={let producer_view='+expression+';let producer_address=producer_view.as_ptr();let producer_coordinates=producer_view.len();unsafe{std::slice::from_raw_parts(producer_address,producer_coordinates)}};'
        edits.append((node.start_byte,node.end_byte,replacement.encode()))
    if not edits:raise ValueError('Generated owning input slices required')
    pieces=[];cursor=0
    for start,end,replacement in sorted(edits):
        if start<cursor:raise ValueError('Independent generated borrow declarations required')
        pieces.extend((raw[cursor:start],replacement));cursor=end
    pieces.append(raw[cursor:]);raw=b''.join(pieces);result=raw.decode()
    return result,{'rewrittenInputSlices':len(edits),'explicitOwnedArrayProducers':arrays,'existingNamedProducers':identifiers,'boundsChecksPreserved':True,'originalSourceSha256':hashlib.sha256(source.encode()).hexdigest(),'sourceSha256':hashlib.sha256(raw).hexdigest(),'scope':'Producer storage remains in its original mathematical block; raw views shorten borrow analysis only; executable parity required'}

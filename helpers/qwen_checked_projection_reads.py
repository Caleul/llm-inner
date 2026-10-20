"""Load checked scalar copies from owned projections without long Vec loans."""
import hashlib
from tree_sitter import Language,Parser
import tree_sitter_rust


def lower(source):
    raw=source.encode();tree=Parser(Language(tree_sitter_rust.language())).parse(raw)
    if tree.root_node.has_error:raise ValueError('Complete Rust syntax required')
    stack=[tree.root_node];groups={};replacements=[];counts={}
    while stack:
        node=stack.pop();stack.extend(node.named_children)
        if node.type!='index_expression':continue
        base=node.named_children[0];index=node.named_children[-1]
        if base.type!='identifier' or index.type=='range_expression':continue
        name=raw[base.start_byte:base.end_byte].decode()
        if name not in ('projected_a','projected_b'):continue
        parent=node.parent
        if parent.type=='reference_expression':raise ValueError('Scalar projection copies only')
        check=node
        while check.parent and check.parent.type!='block':
            check=check.parent
            if check.type in ('assignment_expression','compound_assignment_expr'):
                left=check.child_by_field_name('left')
                if left and left.start_byte<=node.start_byte<left.end_byte:raise ValueError('Immutable projection reads required')
        if check.parent is None:raise ValueError('Locally owned mathematical statement required')
        pure=[index]
        while pure:
            item=pure.pop()
            if item.type not in ('integer_literal','identifier','binary_expression','parenthesized_expression','type_cast_expression','primitive_type'):raise ValueError('Pure scalar projection index required')
            pure.extend(item.named_children)
        group=groups.setdefault(check.start_byte,{'id':len(groups),'bases':{}})
        if name not in group['bases']:
            ordinal=len(group['bases']);stem=f'__qwen_projection_{group["id"]}_{ordinal}';group['bases'][name]=stem
        stem=group['bases'][name];expression=raw[index.start_byte:index.end_byte].decode()
        code='{let scalar_index='+expression+';assert!(scalar_index<'+stem+'_len);unsafe{'+stem+'_ptr.add(scalar_index).read()}}'
        replacements.append((node.start_byte,node.end_byte,code.encode()));counts[name]=counts.get(name,0)+1
    if not replacements:raise ValueError('Owned scalar projection inputs required')
    edits=list(replacements)
    for position,group in groups.items():
        prefix=''.join('let '+stem+'_ptr='+name+'.as_ptr();let '+stem+'_len='+name+'.len();' for name,stem in group['bases'].items())
        edits.append((position,position,prefix.encode()))
    pieces=[];cursor=0
    for start,end,replacement in sorted(edits):
        if start<cursor:raise ValueError('Independent scalar copies required')
        pieces.extend((raw[cursor:start],replacement));cursor=end
    pieces.append(raw[cursor:]);result=b''.join(pieces)
    return result.decode(),{'checkedScalarProjectionReads':len(replacements),'readsPerProducer':counts,'pointerSnapshots':sum(len(group['bases']) for group in groups.values()),'boundsChecksPreserved':True,'originalSourceSha256':hashlib.sha256(raw).hexdigest(),'sourceSha256':hashlib.sha256(result).hexdigest(),'scope':'Immutable owned F32 projection copies; values, guards and mathematical ordering preserved; executable parity required'}

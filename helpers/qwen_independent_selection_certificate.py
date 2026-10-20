"""Certify entry equivalence to joint coordinates without reexecuting every row."""
import re
from tree_sitter import Language,Parser
import tree_sitter_rust

TAIL='assert_eq!(logits.len(),248320);if !joint_output.is_null(){assert_eq!(bound_row,248320);std::ptr::copy_nonoverlapping(logits.as_ptr(),joint_output,248320);logits[0]}else{assert!(bound_row<248320);logits[bound_row]}'


def certify(source,owner):
    if not re.fullmatch(r'qwen(?:_n[1-9][0-9]*)?_math_owner',owner):raise ValueError('Exact independent owner required')
    raw=source.encode();tree=Parser(Language(tree_sitter_rust.language())).parse(raw)
    if tree.root_node.has_error:raise ValueError('Complete owning source required')
    stack=[tree.root_node];owners=[];stages=[]
    while stack:
        node=stack.pop();stack.extend(node.named_children)
        if node.type!='function_item':continue
        name=node.child_by_field_name('name');label=raw[name.start_byte:name.end_byte].decode()
        if label==owner:owners.append(node)
        if label.startswith('__qwen_compile_stage_'):
            # Other fixed contexts can be present in the same linked source;
            # each stage remains independent of the output-selection registers.
            text=raw[node.start_byte:node.end_byte].decode()
            if re.search(r'\b(?:bound_row|joint_output)\b',text):raise ValueError('Output selection entered mathematical producers')
            stages.append(node)
    if len(owners)!=1 or len(stages)<65:raise ValueError('One owner and complete mathematical stages required')
    body=owners[0].child_by_field_name('body');text=raw[body.start_byte+1:body.end_byte-1].decode()
    if not text.endswith(TAIL):raise ValueError('Exact coordinate selection and copy-only joint tail required')
    prefix=text[:-len(TAIL)]
    if re.search(r'\b(?:bound_row|joint_output|return)\b',prefix):raise ValueError('Independent/joint selection changes earlier mathematical execution')
    calls=re.findall(r'__qwen_compile_stage_(\d+)\(',prefix)
    if list(map(int,calls))!=list(range(65)):raise ValueError('Every joint/individual call must execute identical ordered mathematical stages')
    cpu_tail=prefix.endswith('let logits=__qwen_compile_stage_64(&stage_output[..],own_payload);')
    gpu_tail=prefix.startswith('assert_eq!') and 'let logits={' in prefix and prefix.endswith('__qwen_compile_stage_64(&stage_output,own_payload,&batch);batch.read(&stage_output)}};')
    if not (cpu_tail or gpu_tail):raise ValueError('Complete last-position vector must dominate output selection')
    return {'scope':'Conditional composition certificate: combine with actual joint all-coordinate parity and every machine entry binding for this fixed N and tested input corpus','entries':248320,'mathematicsIdenticalBeforeJointOrIndependentSelection':True,'rowAndJointPointerAbsentFromAllMathematicalProducers':True,'jointTailCopiesAllCoordinatesWithoutMathematics':True,'independentTailSelectsItsOwnUnmodifiedCoordinate':True,'individualEntryReexecutionNotRequiredForEveryRow':True,'fullNumericalInputDomainAdmitted':False,'fullContextDomainAdmitted':False}

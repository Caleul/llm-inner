"""Native entries owning a shared complete mathematical instruction region.

Every entry binds its own output constant and clears the optional output
pointer. It branches into the same complete instruction region, without a
call to another inference function. Instruction sharing is not activation
sharing. The supplied region must independently close all input dependencies.
"""
import re


def lower_external_transfers(assembly):
    """Use ABI scratch x16 for external branches beyond Darwin's128MiB.

    This preserves ordinary calls/tail calls and does not introduce model
    functions. Local mathematical branches and scalar entries remain intact.
    """
    counter=0
    addresses={}
    def replace(match):
        nonlocal counter
        kind,target=match.groups();counter+=1
        literal=addresses.setdefault(target,f'_qwen_abi_address_{len(addresses)}')
        transfer='blr' if kind=='bl' else 'br'
        return f'\tadrp x16, {literal}@PAGE\n\tldr x16, [x16, {literal}@PAGEOFF]\n\t{transfer} x16'
    text=re.sub(r'^\s*(bl|b)\s+(_[A-Za-z_0-9.$]+)\s*(?:;[^\n]*)?$',replace,assembly,flags=re.M)
    data=['\n.section __DATA_CONST,__const','.p2align 3']
    for target,label in addresses.items():
        data.extend(['.globl '+label,'.private_extern '+label,label+':','.quad '+target])
    return text+'\n'.join(data)+'\n',counter


def entries(count,*,body_label='Lqwen_complete_math'):
    if not isinstance(count,int) or not 1<=count<=248320:
        raise ValueError('Complete positive vocabulary entry count required')
    if not re.fullmatch(r'L[A-Za-z_0-9]+',body_label):raise ValueError('Local mathematical block label required')
    text=[]
    for row in range(count):
        text.extend([f'.globl _qwen_logit_{row}',f'_qwen_logit_{row}:',
            f'movz x2, #{row&0xffff}',f'movk x2, #{row>>16}, lsl #16',
            'mov x3, xzr',f'b {body_label}'])
    return '\n'.join(text)+'\n'


def incorporate(assembly,count,*,owner='qwen_math_owner',namespace=None):
    if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*',owner):raise ValueError('Safe compiler owner symbol required')
    symbol='_'+owner;label='Lqwen_complete_math'
    owner_label=re.compile(r'^'+re.escape(symbol)+r':\s*$',re.M)
    if len(list(owner_label.finditer(assembly)))!=1:raise ValueError('Exactly one complete mathematical region required')
    assembly=re.sub(r'^\s*\.(?:globl|private_extern|no_dead_strip)\s+'+re.escape(symbol)+r'\s*(?:;[^\n]*)?$', '',assembly,flags=re.M)
    # A private relocation alias avoids Darwin's invalid embedded page addend
    # when a joint harness takes the address of a very distant local label.
    # Scalar entries still branch directly into the local instruction block.
    alias='_qwen_joint_region'
    assembly=owner_label.sub(entries(count,body_label=label)+'.globl '+alias+'\n.private_extern '+alias+'\n.no_dead_strip '+alias+'\n'+alias+':\n'+label+':',assembly)
    assembly=re.sub(r'(?<![A-Za-z_0-9.$])'+re.escape(symbol)+r'(?![A-Za-z_0-9.$])',alias,assembly)
    table=['\n.section __DATA_CONST,__const',' .p2align 3','.globl _qwen_logit_entries','_qwen_logit_entries:']
    table.extend(f'.quad _qwen_logit_{row}' for row in range(count))
    assembly+='\n'.join(table)+'\n'
    if re.search(r'(?<![A-Za-z_0-9.$])'+re.escape(symbol)+r'(?![A-Za-z_0-9.$])',assembly):
        raise ValueError('External inference owner symbol survived lowering')
    if namespace is not None:
        if not re.fullmatch(r'qwen_n[1-9][0-9]*',namespace):raise ValueError('Fixed context symbol namespace required')
        assembly=assembly.replace('_qwen_logit_', '_'+namespace+'_logit_').replace('_qwen_joint_region','_'+namespace+'_joint_region').replace('Lqwen_complete_math','L'+namespace+'_complete_math')
    return assembly


def audit_entries(assembly,count):
    pattern=re.compile(r'_qwen_logit_(\d+):\nmovz x2, #(\d+)\nmovk x2, #(\d+), lsl #16\nmov x3, xzr\nb Lqwen_complete_math\n')
    matches=list(pattern.finditer(assembly))
    if len(matches)!=count:raise ValueError('Every public output must own a complete entry block')
    for expected,match in enumerate(matches):
        row,lo,hi=map(int,match.groups())
        if row!=expected or (hi<<16)|lo!=expected:raise ValueError('Output literal binding differs')
    if assembly.count('Lqwen_complete_math:')!=1:raise ValueError('Exactly one shared instruction region required')
    return {'entries':count,'entryArguments':'Original embedding pointer and length only',
        'rowConstantOwnedByEachEntry':True,'optionalOutputPointerClearedByEveryEntry':True,
        'externalInferenceCallInEntry':False,'instructionSharing':True,'activationSharingAcrossCalls':False,
        'wholeModelAdmitted':False,'scope':'Entry binding/control-flow certificate only; actual model math and parity must be validated separately'}


def incorporate_contexts_stream(source,destination,lengths,count=248320):
    """Stream fixed-context entry lowering without duplicating large archives."""
    lengths=sorted(lengths)
    if len(set(lengths))!=len(lengths) or not lengths or any(type(n) is not int or not 1<=n<=262144 for n in lengths):raise ValueError('Distinct supported compile-time lengths required')
    owners={f'_qwen_n{n}_math_owner':n for n in lengths};seen={n:0 for n in lengths};addresses={};transfers=0
    branch=re.compile(r'^\s*(bl|b)\s+(_[A-Za-z_0-9.$]+)\s*(?:;[^\n]*)?$')
    with open(source) as incoming,open(destination,'w') as out:
        for line in incoming:
            if 'math_owner' in line:
                for symbol,n in owners.items():
                    if re.fullmatch(r'\s*\.(?:globl|private_extern|no_dead_strip)\s+'+re.escape(symbol)+r'\s*(?:;[^\n]*)?',line.rstrip('\n')):line='';break
                    if re.fullmatch(re.escape(symbol)+r':\s*',line):
                        seen[n]+=1
                        if seen[n]!=1:raise ValueError('Duplicate owning mathematical region')
                        namespace=f'qwen_n{n}';label='L'+namespace+'_complete_math';alias='_'+namespace+'_joint_region'
                        line=entries(count,body_label=label).replace('_qwen_logit_','_'+namespace+'_logit_')+f'.globl {alias}\n.private_extern {alias}\n.no_dead_strip {alias}\n{alias}:\n{label}:\n'
                        break
                    line=re.sub(r'(?<![A-Za-z_0-9.$])'+re.escape(symbol)+r'(?![A-Za-z_0-9.$])',f'_qwen_n{n}_joint_region',line)
            match=branch.fullmatch(line.rstrip('\n'))
            if match:
                kind,target=match.groups();literal=addresses.setdefault(target,f'_qwen_abi_address_{len(addresses)}');transfers+=1
                line=f'\tadrp x16, {literal}@PAGE\n\tldr x16, [x16, {literal}@PAGEOFF]\n\t'+('blr' if kind=='bl' else 'br')+' x16\n'
            out.write(line)
        if any(v!=1 for v in seen.values()):raise ValueError('Exactly one complete region per fixed context required')
        for n in lengths:
            namespace=f'qwen_n{n}';out.write(f'\n.section __DATA_CONST,__const\n .p2align 3\n.globl _{namespace}_logit_entries\n_{namespace}_logit_entries:\n')
            for row in range(count):out.write(f'.quad _{namespace}_logit_{row}\n')
        out.write('\n.section __DATA_CONST,__const\n.p2align 3\n')
        for target,label in addresses.items():out.write(f'.globl {label}\n.private_extern {label}\n{label}:\n.quad {target}\n')
    return {'contexts':lengths,'entriesPerContext':count,'externalTransfersLowered':transfers,'streaming':True,'numericalAdmission':False}

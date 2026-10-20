"""Share repeated scalar instruction producers inside the owning inference body."""
import hashlib,json,re


def share(source):
    bodies={};occurrences=0;original=0;retained=0
    def replace(match):
        nonlocal occurrences,original,retained
        literal=match.group()
        if not literal.startswith('".inst '):return literal
        instructions=json.loads(literal)
        lines=instructions.splitlines()
        if not lines or any(not re.fullmatch(r'\.inst 0x[0-9a-f]{8}',line) for line in lines):raise ValueError('Exact owned ARM instruction words required')
        occurrences+=1;original+=len(lines)
        sha=hashlib.sha256(instructions.encode()).hexdigest();label='Lqwen_owned_cpu_'+sha
        if sha in bodies:return json.dumps('bl '+label)
        bodies[sha]=len(lines);retained+=len(lines)
        # Save the local mathematical return address even if a primitive uses
        # x30 as scratch. This block is defined inside the same inference body.
        code='b '+label+'_end\n'+label+':\nstr x30,[sp,#-16]!\n'+instructions+'\nldr x30,[sp],#16\nret\n'+label+'_end:\nbl '+label
        return json.dumps(code)
    result=re.sub(r'"(?:[^"\\]|\\.)*"',replace,source)
    if not occurrences:raise ValueError('Owned ARM producers required')
    # Local calls use sixteen stack bytes, so do not claim nostack. The C ABI
    # clobber declaration remains attached to every producer invocation.
    result=result.replace(',options(nostack));',');')
    result='#![allow(named_asm_labels)]\n'+result
    return result,{'owningInstructionBodies':len(bodies),'producerInvocations':occurrences,'originalInstructionWords':original,'retainedInstructionWords':retained,'externalMathematicalCalls':False,'persistentActivationCache':False,'mathInstructionsChanged':False,'scope':'Local instruction sharing only; actual executable parity required'}

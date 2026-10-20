"""Fail-closed admission for fully substituted, loop-free Qwen expressions.

Kernel parity is a separate proof and never implies final compiler admission.
"""
import argparse
import json
import re
from pathlib import Path

class ContractViolation(ValueError):
    pass

def code_only(source):
    # Preserve line offsets. Raw Rust strings, ordinary strings and comments
    # must not turn diagnostic text/shader strings into executable Rust tokens.
    pattern=r'r(?P<hashes>\#*)"[\s\S]*?"(?P=hashes)|"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/'
    return re.sub(pattern,lambda m: ''.join('\n' if c=='\n' else ' ' for c in m[0]),source)

def inspect_source(source):
    code=code_only(source)
    patterns={
      'runtimeLoop':r'\b(?:for|while|loop)\b',
      'runtimeIterator':r'\.(?:iter|iter_mut|map|flat_map|fold|zip|chunks|chunks_exact|step_by)\s*\(',
      'runtimePackedWeightAccess':r'\b(?:load_w|load_s|load_b|qwen_payload_ptr|initialize_payload|mmap|AtomicPtr)\b|\binclude_bytes!\s*\(',
      'layerRuntime':r'\bqwen_layer[0-9]+\b|\b(?:predict_single|predict_wide|predict_matrix)\s*\(',
      'activationState':r'\blet\s+(?:mut\s+)?(?:state|history|cache|keys|values)\s*[=:]',
    }
    violations=[]
    # GPU math is executable code too: Rust string erasure must not hide
    # projection loops in emitted Metal kernels. Ordinary diagnostic strings
    # remain ignored; inspect only strings that actually contain kernel code.
    literal_pattern=r'r(?P<shader_hashes>\#*)"(?P<raw_shader>[\s\S]*?)"(?P=shader_hashes)|"(?:\\.|[^"\\])*"'
    for literal in re.finditer(literal_pattern,source):
      if literal.group('raw_shader') is not None:shader=literal.group('raw_shader')
      else:
        try:shader=json.loads(literal[0])
        except (ValueError,TypeError):continue
      shader_code=code_only(shader)
      if not re.search(r'\bkernel\s+void\b',shader_code):continue
      loops=list(re.finditer(patterns['runtimeLoop'],shader_code))
      if loops:
        violations.append({'kind':'embeddedKernelRuntimeLoop','count':len(loops),'firstLine':source[:literal.start()].count('\n')+1,'shaderLine':shader_code[:loops[0].start()].count('\n')+1})
    # Locals are allowed. Every scalar producer reference must already have
    # a definition in the same output function; closure is also validated on
    # the compiler descriptor before emission. This lexical audit alone is
    # not a universal semantic proof of arbitrary Rust.
    for function in re.finditer(r'\bfn\s+(?:predict_logit[0-9]+|logit)\s*\([^{}]*\)[^{]*\{',code):
      start=function.end();depth=1;end=start
      while end<len(code) and depth:
        depth+=(code[end]=='{')-(code[end]=='}');end+=1
      body=code[start:end-1];available=set()
      for statement in body.split(';'):
        definition=re.search(r'\blet\s+(v[0-9]+)\s*(?::[^=]+)?=',statement)
        rhs=statement[definition.end():] if definition else statement
        missing=set(re.findall(r'\bv[0-9]+\b',rhs))-available
        if missing:violations.append({'kind':'unresolvedOutputProducer','names':sorted(missing),'firstLine':code[:start].count('\n')+1})
        if definition:
          if definition[1] in available:violations.append({'kind':'duplicateOutputProducer','names':[definition[1]]})
          available.add(definition[1])
    for kind,pattern in patterns.items():
      matches=list(re.finditer(pattern,code))
      if matches:
        violations.append({'kind':kind,'count':len(matches),'firstLine':code[:matches[0].start()].count('\n')+1})
    return {'loopFreeExpressionStructure':not violations,'violations':violations}

def admit(sources,metadata,*,required_context=262144,required_logits=248320):
    audits=[{'source':str(p),**inspect_source(Path(p).read_text())} for p in sources]
    failures=[]
    if not audits:failures.append('No emitted source provided')
    if not all(a['loopFreeExpressionStructure'] for a in audits):failures.append('Source violates fully substituted expression contract')
    if metadata.get('inputContextDomain')!=[1,required_context]:failures.append('Complete input context domain absent or changed')
    if metadata.get('outputLogits')!=required_logits:failures.append('Complete last-position logits absent')
    if metadata.get('fullySubstituted') is not True:failures.append('Complete output dependency resolution not proved')
    metrics=metadata.get('operationCertificate',{})
    if not metrics.get('semanticsPreserved') or not isinstance(metrics.get('before'),int) or not isinstance(metrics.get('after'),int) or metrics['after']>=metrics['before']:
      failures.append('Semantics-preserving arithmetic reduction not demonstrated')
    if metadata.get('nativeBinaryParity') is not True:failures.append('Compiled binary native parity absent')
    if not metadata.get('binarySha256'):failures.append('Compiled binary identity absent')
    return {'admitted':not failures,'finalArtifactAdmitted':not failures,'failures':failures,'sources':audits,
            'kernelParityIndependent':True,'contract':'Input-only per-output mathematical functions with completely defined local scalar producers; bounded output concurrency; no runtime projection loops or external activation producers'}

def require_final(report):
    if not report['admitted']:raise ContractViolation('; '.join(report['failures']))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path,nargs='+');p.add_argument('--metadata',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    report=admit(a.source,json.loads(a.metadata.read_text()));a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'admitted':report['admitted'],'failures':report['failures']}));return int(not report['admitted'])
if __name__=='__main__':raise SystemExit(main())

#!/usr/bin/env python3
"""Incorporate independently callable fixed-context entries into one linked router."""
import json,os,subprocess,sys
from pathlib import Path
from qwen_multi_entry_math import incorporate_contexts_stream
from qwen_compact_assembly_literals import compact


def main():
    source=Path(os.environ['QWEN_CONTEXT_ASSEMBLY']);bindings=json.loads(os.environ['QWEN_CONTEXT_BINDINGS'])
    candidates=[(i,Path(arg)) for i,arg in enumerate(sys.argv[1:]) if arg.endswith('-cgu.0.rcgu.o')]
    if len(candidates)!=1:raise ValueError('Exactly one owning Rust object required')
    assembly=source.with_name(source.stem+'-entries.s');obj=assembly.with_suffix('.o')
    certificate=incorporate_contexts_stream(source,assembly,bindings)
    source.with_suffix('.entry-lowering.json').write_text(json.dumps(certificate,indent=2)+'\n')
    compacted=source.with_name(source.stem+'-entries-compact.s')
    literal_certificate=compact(assembly,compacted,source.with_name('embedded-assembly-literals.bin'))
    source.with_suffix('.literal-incorporation.json').write_text(json.dumps(literal_certificate,indent=2)+'\n')
    subprocess.run(['clang','-c',str(compacted),'-o',str(obj)],check=True)
    arguments=sys.argv[1:];arguments[candidates[0][0]]=str(obj)
    source.with_suffix('.link-arguments.json').write_text(json.dumps(arguments,indent=2)+'\n')
    subprocess.run(['cc',*arguments],check=True)

if __name__=='__main__':main()

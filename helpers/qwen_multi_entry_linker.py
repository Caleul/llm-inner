#!/usr/bin/env python3
"""Rust linker adapter incorporating all scalar entries into their math region.

Retains Rust's allocator, standard libraries and platform link arguments.
Only the primary code-generation object is replaced by its lowered assembly.
"""
import os
import json
from pathlib import Path
import subprocess
import sys
from qwen_multi_entry_math import incorporate, audit_entries, lower_external_transfers


def main():
    source=Path(os.environ['QWEN_ENTRY_ASSEMBLY'])
    count=int(os.environ['QWEN_ENTRY_COUNT'])
    candidates=[(i,Path(arg)) for i,arg in enumerate(sys.argv[1:])
                if arg.endswith('-cgu.0.rcgu.o')]
    if len(candidates)!=1:
        raise ValueError('Exactly one primary Rust object is required')
    text=incorporate(source.read_text(),count)
    text,_=lower_external_transfers(text)
    audit_entries(text,count)
    assembly=source.with_name(source.stem+'-entries.s')
    obj=assembly.with_suffix('.o')
    assembly.write_text(text)
    subprocess.run(['clang','-c',str(assembly),'-o',str(obj)],check=True)
    arguments=sys.argv[1:]
    arguments[candidates[0][0]]=str(obj)
    source.with_suffix('.link-arguments.json').write_text(json.dumps(arguments,indent=2)+'\n')
    subprocess.run(['cc',*arguments],check=True)


if __name__=='__main__':main()

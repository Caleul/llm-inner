"""Expose exact owned ARM instruction lengths to LLVM branch relaxation."""
import json
from pathlib import Path
import re
import struct


def expand(source):
    records=[]
    def replace(match):
        literal=match.group()
        try:value=json.loads(literal)
        except json.JSONDecodeError:return literal
        if not value.startswith('.incbin "') or not value.endswith('"'):return literal
        path=Path(value[len('.incbin "'):-1]);data=path.read_bytes()
        if not data or len(data)%4:raise ValueError('Complete ARM64 instruction words required')
        # One instruction per line gives LLVM the true inline assembly size.
        instructions='\n'.join(f'.inst 0x{word:08x}' for (word,) in struct.iter_unpack('<I',data))
        records.append({'path':str(path),'bytes':len(data),'instructions':len(data)//4})
        return json.dumps(instructions)
    result=re.sub(r'"(?:[^"\\]|\\.)*"',replace,source)
    return result,{'expandedInlineArmBlobs':records,'semanticBytesChanged':False}

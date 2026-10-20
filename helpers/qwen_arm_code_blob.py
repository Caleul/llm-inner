"""Embed already assembled scalar instructions in Rust at compile time.

Code bytes are never interpreted. The CPU executes them directly inside the
input-only Rust function. Reject Mach-O relocations: no external math/data
symbols may enter this code blob. This is an Apple ARM64 build backend.
"""
import hashlib
import os
import struct
import tempfile
from pathlib import Path


def text_section(path):
    data=Path(path).read_bytes()
    if len(data)<32 or struct.unpack_from('<I',data)[0]!=0xfeedfacf:
        raise ValueError('Expected little-endian Mach-O64 object')
    cpu=struct.unpack_from('<I',data,4)[0]
    if cpu!=0x0100000c:raise ValueError('Expected ARM64 object')
    commands=struct.unpack_from('<I',data,16)[0];offset=32;found=[]
    for _ in range(commands):
        if offset+8>len(data):raise ValueError('Truncated Mach-O command')
        command,size=struct.unpack_from('<II',data,offset)
        if size<8 or offset+size>len(data):raise ValueError('Invalid Mach-O command')
        if command==0x19:
            sections=struct.unpack_from('<I',data,offset+64)[0]
            for index in range(sections):
                start=offset+72+index*80
                if start+80>offset+size:raise ValueError('Truncated section')
                name=data[start:start+16].split(b'\0',1)[0]
                if name!=b'__text':continue
                length=struct.unpack_from('<Q',data,start+40)[0]
                file_offset=struct.unpack_from('<I',data,start+48)[0]
                relocations=struct.unpack_from('<I',data,start+60)[0]
                if relocations:raise ValueError('External or unresolved scalar-code relocation')
                if file_offset+length>len(data) or length%4:raise ValueError('Truncated or unaligned ARM64 code')
                found.append(data[file_offset:file_offset+length])
        offset+=size
    if len(found)!=1 or not found[0]:raise ValueError('Exactly one nonempty text section required')
    return found[0]


def assemble(source):
    from qwen_self_contained_run import timed
    source=Path(source);object_path=source.with_suffix('.o')
    _,metrics=timed(['/usr/bin/clang','-arch','arm64','-c','-x','assembler',str(source),'-o',str(object_path)],
                    stderr_path=source.with_suffix('.assemble.log'),timeout=900)
    code=text_section(object_path);digest=hashlib.sha256(code).hexdigest()
    destination=source.parent/('closed-code-'+digest+'.bin')
    fd,temporary=tempfile.mkstemp(prefix=destination.name,suffix='.tmp',dir=destination.parent)
    with os.fdopen(fd,'wb') as stream:stream.write(code)
    os.replace(temporary,destination)
    return destination,{'file':destination.name,'bytes':len(code),'sha256':digest,
        'unresolvedRelocations':0,'interpretedAtRuntime':False,'assembly':metrics}

"""Embed assembly literal bytes with .incbin at compile time, preserving exact data."""
import codecs,hashlib,json,re
from pathlib import Path


def compact(source,destination,data,*,minimum=4096):
    source=Path(source);destination=Path(destination);data=Path(data);path=str(data.resolve())
    if any(v in path for v in ('"','\\','\n')):raise ValueError('Safe assembly data path required')
    count=0;offset=0;sha=hashlib.sha256();text_before=0;text_after=0
    with source.open() as incoming,destination.open('w') as out,data.open('wb') as payload:
        for line in incoming:
            text_before+=len(line)
            if len(line)>=minimum and line.lstrip().startswith(('.ascii','.asciz')):
                directive,literal=line.strip().split(None,1)
                if directive not in ('.ascii','.asciz') or not literal.startswith('"') or not literal.endswith('"'):raise ValueError('One complete assembly string required')
                escaped=literal[1:-1]
                # Validate C escapes before decoding; no unknown escape can be
                # retained as a changed byte sequence by Python's decoder.
                if '\\' in re.sub(r'\\(?:[0-7]{1,3}|x[0-9a-fA-F]{2}|[\\"abfnrtv])','',escaped):raise ValueError('Unknown assembly byte escape')
                value=codecs.decode(escaped,'unicode_escape').encode('latin1')
                if directive=='.asciz':value+=b'\0'
                payload.write(value);sha.update(value)
                line=f'\t.incbin "{path}",{offset},{len(value)}\n';offset+=len(value);count+=1
            out.write(line);text_after+=len(line)
    return {'scope':'Compile-time literal storage only; runtime arithmetic unchanged','literals':count,'literalBytes':offset,'literalSha256':sha.hexdigest(),'assemblyTextBytesBefore':text_before,'assemblyTextBytesAfter':text_after,'runtimeSidecarRequired':False}

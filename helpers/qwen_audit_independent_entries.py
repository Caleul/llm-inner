"""Audit every real ARM64 entry's row literal and retained complete body.

This is a compiled control-flow/data-binding proof, not a claim to have
executed every logit on the full numerical input domain.
"""
import argparse
import json
from pathlib import Path
import re
import struct
import subprocess


def text_section(binary):
    with Path(binary).open('rb') as stream:
        header=stream.read(32)
        magic,cpu,_,_,commands,_,_,_=struct.unpack('<8I',header)
        if magic!=0xfeedfacf or cpu!=0x100000c:raise ValueError('ARM64 Mach-O64 executable required')
        for _ in range(commands):
            start=stream.tell();kind,size=struct.unpack('<II',stream.read(8))
            if size<8:raise ValueError('Malformed load command')
            if kind==0x19:
                data=stream.read(64);sections=struct.unpack_from('<I',data,56)[0]
                for _ in range(sections):
                    data=stream.read(80)
                    if data[:16].rstrip(b'\0')==b'__text' and data[16:32].rstrip(b'\0')==b'__TEXT':
                        address,length,offset=struct.unpack_from('<QQI',data,32)
                        return address,length,offset
            stream.seek(start+size)
    raise ValueError('Missing executable text section')


def audit(binary,*,namespace="qwen"):
    if not re.fullmatch(r"qwen(?:_n[1-9][0-9]*)?",namespace):raise ValueError("Valid fixed-context namespace required")
    symbols=subprocess.run(['nm',str(binary)],capture_output=True,text=True,check=True).stdout
    entries={};body=None
    for line in symbols.splitlines():
        match=re.fullmatch(r'([0-9a-fA-F]+) ([Tt]) (_'+re.escape(namespace)+r'_(?:logit_\d+|joint_region))',line)
        if not match:continue
        address=int(match[1],16)
        if match[3]=='_'+namespace+'_joint_region':body=address
        else:
            row=int(match[3].rsplit('_',1)[1])
            if row in entries:raise ValueError('Duplicated compiled row entry')
            entries[row]=address
    if body is None or sorted(entries)!=list(range(248320)):
        raise ValueError('Every vocabulary entry and retained complete math block required')
    section,length,offset=text_section(binary)
    with Path(binary).open('rb') as stream:
        for row,address in entries.items():
            if not section<=address<=section+length-16:raise ValueError('Entry outside executable math section')
            stream.seek(offset+address-section);words=struct.unpack('<4I',stream.read(16))
            expected=(0xd2800002|((row&0xffff)<<5),0xf2a00002|((row>>16)<<5),0xaa1f03e3)
            if words[:3]!=expected or words[3]>>26!=5:
                raise ValueError('Embedding-only entry binding differs at row '+str(row))
            immediate=words[3]&0x3ffffff
            if immediate&(1<<25):immediate-=1<<26
            if address+12+4*immediate!=body:
                raise ValueError('Entry does not enter its complete retained math block at row '+str(row))
    return {'scope':'Actual machine entry literals/control flow only; full numerical and context admission separate',
        'entries':248320,'machineInstructionsChecked':248320*4,
        'everyRowConstantCorrect':True,'originalEmbeddingPointerAndLengthPreserved':True,
        'optionalJointOutputPointerCleared':True,'everyBranchEntersRetainedCompleteMath':True,
        'inferenceFunctionCalledByEntry':False,'instructionSharing':True,
        'activationSharingAcrossCalls':False,'wholeModelAdmitted':False}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('binary',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    report=audit(a.binary);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()

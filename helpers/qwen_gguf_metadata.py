"""Compile-time GGUF v3 metadata and tensor directory; no runtime model loader."""
import json,struct
from pathlib import Path

FORMATS={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}

def read(path):
    with Path(path).open('rb') as stream:
        def raw(count):
            data=stream.read(count)
            if len(data)!=count:raise ValueError('Truncated GGUF metadata')
            return data
        def scalar(fmt):return struct.unpack('<'+fmt,raw(struct.calcsize(fmt)))[0]
        def string():
            size=scalar('Q')
            if size>128*1024*1024:raise ValueError('GGUF string exceeds metadata limit')
            return raw(size).decode('utf-8')
        def value(kind):
            if kind in FORMATS:return scalar(FORMATS[kind])
            if kind==8:return string()
            if kind==9:
                subtype=scalar('I');count=scalar('Q')
                if subtype==9 or count>10000000:raise ValueError('Invalid GGUF metadata array')
                return [value(subtype) for _ in range(count)]
            raise ValueError('Unsupported GGUF metadata type')
        if raw(4)!=b'GGUF' or scalar('I')!=3:raise ValueError('GGUF v3 required')
        tensors_count=scalar('Q');fields_count=scalar('Q')
        if tensors_count>100000 or fields_count>100000:raise ValueError('Invalid GGUF directory counts')
        metadata={}
        for _ in range(fields_count):
            key=string()
            if key in metadata:raise ValueError('Duplicate GGUF key')
            metadata[key]=value(scalar('I'))
        tensors={}
        for _ in range(tensors_count):
            name=string();dimensions=scalar('I')
            if not 1<=dimensions<=4:raise ValueError('Invalid GGUF tensor dimensions')
            shape=[scalar('Q') for _ in range(dimensions)]
            if not all(shape) or name in tensors:raise ValueError('Invalid GGUF tensor directory')
            tensors[name]={'shapeGgml':shape,'type':scalar('I'),'relativeOffset':scalar('Q')}
        alignment=metadata.get('general.alignment',32)
        if type(alignment) is not int or alignment<1 or alignment&(alignment-1):raise ValueError('Invalid GGUF alignment')
        start=(stream.tell()+alignment-1)//alignment*alignment
        for tensor in tensors.values():tensor['offset']=start+tensor['relativeOffset']
        return {'version':3,'metadata':metadata,'tensors':tensors,'tensorDataOffset':start}

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('path');parser.add_argument('output');args=parser.parse_args()
    Path(args.output).write_text(json.dumps(read(args.path),ensure_ascii=False,separators=(',',':'))+'\n')

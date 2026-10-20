"""Fixed-context scalar RoPE with compile-time native coefficient substitution."""
import hashlib
import json
import mmap
from pathlib import Path
import struct
from qwen_stream_projection import GlobalProducers


class RopeConstants:
    def __init__(self, path):
        self.path=Path(path)
        self.metadata=json.loads(self.path.with_suffix('.json').read_text())
        if (self.metadata.get('architecture'),self.metadata.get('positions'),
            self.metadata.get('rotaryPairs'),self.metadata.get('theta'))!=(
                'applegpu_g15s',262143,32,1e7):
            raise ValueError('Complete native rotary constant domain required')
        if self.path.stat().st_size!=262143*32*2*4:
            raise ValueError('Incomplete native rotary constants')
        digest=hashlib.sha256()
        with self.path.open('rb') as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
        if digest.hexdigest()!=self.metadata['sha256']:
            raise ValueError('Rotary constant provenance mismatch')
        self.stream=self.path.open('rb')
        self.data=mmap.mmap(self.stream.fileno(),0,access=mmap.ACCESS_READ)

    def pair(self, position, dimension):
        if not 0<=position<262143 or not 0<=dimension<32:
            raise ValueError('Rotary constant outside complete context domain')
        return struct.unpack_from('<ff',self.data,(position*32+dimension)*8)

    def close(self):
        self.data.close();self.stream.close()


def lower(store, rows, *, heads, head_width, rotary_width, theta, constants=None):
    if heads not in (4,24) or head_width!=256 or rotary_width!=64 or theta!=1e7:
        raise ValueError('Actual Qwen rotary geometry required')
    if not 1<=len(rows)<262144 or any(len(row)!=heads*head_width for row in rows):
        raise ValueError('Complete fixed-context rotary producers required')
    if constants is None and len(rows)>1:
        raise ValueError('Native rotary coefficient domain has not been compiled')
    builder=GlobalProducers(store,());outputs=[]
    with store.db:
        for position,row in enumerate(rows):
            current=list(row)
            for head in range(heads):
                for dimension in range(32):
                    cosine,sine=(1.,0.) if constants is None else constants.pair(position,dimension)
                    first=row[head*256+dimension]
                    second=row[head*256+dimension+32]
                    # Preserve products with zero, signed zeros and nonfinites.
                    # Never replace position zero with an unconditional copy.
                    a=builder.operation('R32(X999999900 - X999999901)',
                        builder.multiply(first,repr(cosine)),builder.multiply(second,repr(sine)))
                    b=builder.add(builder.multiply(first,repr(sine)),builder.multiply(second,repr(cosine)))
                    current[head*256+dimension]=builder.operation('RBF16(X999999900)',a)
                    current[head*256+dimension+32]=builder.operation('RBF16(X999999900)',b)
            outputs.append(tuple(current))
    return tuple(outputs)

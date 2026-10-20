"""Build-time unrolling of Qwen depthwise causal convolution.

Inputs are bindings to all projection producers, in chronological order.
No session cache, temporal loop or projection loop enters emitted inference.
This stage is admitted only for the supplied sequence geometry and corpus.
"""
import hashlib
import json
import struct
from qwen_stream_projection import GlobalProducers,literal,bf16_binding


def convolution(store,reader,name,sequences):
    data,start,info=reader.tensors[name]
    if info['dtype']!='BF16' or len(info['shape'])!=3 or info['shape'][2]!=1:
        raise ValueError('Certified BF16 depthwise convolution geometry required')
    channels,kernel,_=info['shape'];sequences=tuple(tuple(row) for row in sequences)
    if not sequences or any(len(row)!=channels for row in sequences):raise ValueError('Complete chronological projection bindings required')
    if any(not bf16_binding(store,value) for row in sequences for value in row):raise ValueError('Unresolved or uncertified BF16 convolution input')
    coefficient_bytes=bytes(data[start:start+channels*kernel*2])
    signature=hashlib.sha256(json.dumps({'inputs':sequences,'coefficients':hashlib.sha256(coefficient_bytes).hexdigest(),
        'schedule':'chronological FMA32 then BF16 then SiLU','generator':hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest()},sort_keys=True).encode()).hexdigest()
    stage=name+':causal:'+str(len(sequences))
    old=store.db.execute('SELECT signature,outputs FROM stages WHERE name=?',(stage,)).fetchone()
    if old:
        if old[0]!=signature:raise ValueError('Convolution provenance changed')
        outputs=json.loads(old[1])
        if any(not store.resolved(value) for row in outputs for value in row):raise ValueError('Incomplete convolution stage')
        return tuple(map(tuple,outputs))
    serial=store.serial;builder=GlobalProducers(store,())
    try:
        store.db.execute('BEGIN IMMEDIATE');outputs=[]
        for position in range(len(sequences)):
            current=[]
            for channel in range(channels):
                accumulator='0.0'
                for tap in range(kernel):
                    source=position-kernel+1+tap
                    value=sequences[source][channel] if source>=0 else '0.0'
                    weight=literal(struct.unpack_from('<H',coefficient_bytes,2*(channel*kernel+tap))[0])
                    accumulator=builder.operation('FMA32(X999999900,X999999901,X999999902)',value,weight,accumulator)
                rounded=builder.operation('RBF16(X999999900)',accumulator)
                current.append(builder.operation('SiluBF16(X999999900)',rounded))
            outputs.append(tuple(current))
        store.db.execute('INSERT INTO stages VALUES (?,?,?)',(stage,signature,json.dumps(outputs)))
        store.db.commit();return tuple(outputs)
    except BaseException:
        store.db.rollback();store.serial=serial;raise

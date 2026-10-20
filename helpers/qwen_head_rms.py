"""Candidate explicit RMS head producer schedule for full-attention width256.

The input and intermediate unit value are BF16. Native executable parity is
required separately: emission does not certify a new head geometry.
"""
import hashlib,json
from pathlib import Path
from qwen_stream_projection import GlobalProducers,bf16_binding,literal


def normalize(store,reader,tensor,values,*,heads,width=256,epsilon=1e-6):
    values=tuple(values)
    if heads<1 or width!=256 or epsilon!=1e-6 or len(values)!=heads*width:raise ValueError('Complete full-attention head geometry required')
    if any(not bf16_binding(store,v) for v in values):raise ValueError('Resolved BF16 head inputs required')
    data,start,info=reader.tensors[tensor]
    if info['dtype']!='BF16' or info['shape']!=[width]:raise ValueError('Actual complete head RMS gamma required')
    gamma=bytes(data[start:start+2*width]);signature=hashlib.sha256(json.dumps({'inputs':values,'heads':heads,'width':width,'epsilon':epsilon,'gamma':gamma.hex(),'generator':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},sort_keys=True).encode()).hexdigest()
    stage='attention-head-rms:'+signature;old=store.db.execute('SELECT outputs FROM stages WHERE name=?',(stage,)).fetchone()
    if old:
        result=tuple(json.loads(old[0]))
        if len(result)!=len(values) or any(not store.resolved(v) for v in result):raise ValueError('Incomplete head RMS producers')
        return result
    builder=GlobalProducers(store,());serial=store.serial
    try:
        store.db.execute('BEGIN IMMEDIATE');result=[]
        for head in range(heads):
            vector=values[head*width:(head+1)*width];lanes=[]
            # Native MLX RMS_N_READS=4 dispatches64 threads at width256.
            # Each SIMD group reduces its own128 coordinates before the
            # two group totals are added. A32-thread/two-tile schedule can
            # round differently even when a sampled BF16 replay agrees.
            for lane in range(64):
                acc='0.0'
                for offset in range(4):
                    value=vector[lane*4+offset];acc=builder.add(acc,builder.multiply(value,value))
                lanes.append(acc)
            totals=[]
            for group in range(2):
                partial=lanes[group*32:(group+1)*32]
                for shift in (1,2,4,8,16):
                    previous=partial[:]
                    for lane in range(32-shift):partial[lane]=builder.add(previous[lane],previous[lane+shift])
                totals.append(partial[0])
            mean=builder.operation('R32(X999999900 / X999999901)',builder.add(*totals),repr(float(width)))
            inverse=builder.operation('RMSRSqrt32(X999999900)',builder.add(mean,builder.operation('R32(X999999900)',repr(epsilon))))
            for i,value in enumerate(vector):
                unit=builder.operation('RBF16(X999999900)',builder.multiply(value,inverse))
                result.append(builder.operation('RBF16(X999999900)',builder.multiply(unit,literal(reader.stored(tensor,i)))))
        store.db.execute('INSERT INTO stages VALUES (?,?,?)',(stage,signature,json.dumps(result)));store.db.commit();return tuple(result)
    except BaseException:
        store.db.rollback();store.serial=serial;raise

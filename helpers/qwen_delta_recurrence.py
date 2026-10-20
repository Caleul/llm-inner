"""Build-time unrolled Dk=128 packed-tree gated delta recurrence.

All history is local causal producers. No persistent inference state or
sequence loop is emitted. This candidate needs native kernel certification.
"""
import hashlib
import json
from pathlib import Path
from qwen_stream_projection import GlobalProducers


def recurrence(store, positions, *, key_heads=16, value_heads=48,
               value_width=128, contracted=True, include_final_state=False):
    positions=tuple(tuple(tuple(x) for x in position) for position in positions)
    if not positions or any(not isinstance(x,int) or x<1 for x in (key_heads,value_heads,value_width)) or value_heads%key_heads or value_width%8:
        raise ValueError('Complete packed recurrence geometry required')
    sizes=(key_heads*128,key_heads*128,value_heads*value_width,value_heads,value_heads)
    for position in positions:
        if len(position)!=5 or tuple(map(len,position))!=sizes:
            raise ValueError('Incomplete q/k/v/g/beta position')
        if any(not store.resolved(x) for values in position for x in values):
            raise ValueError('Unresolved recurrence dependency')
    signature=hashlib.sha256(json.dumps({'positions':positions,'geometry':sizes,
        'contracted':contracted,'includeFinalState':include_final_state,'source':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},sort_keys=True).encode()).hexdigest()
    stage='delta-recurrence:'+signature
    old=store.db.execute('SELECT outputs FROM stages WHERE name=?',(stage,)).fetchone()
    if old:
        outputs=tuple(tuple(x) for x in json.loads(old[0]))
        if len(outputs)!=len(positions)+int(include_final_state) or any(not store.resolved(x) for row in outputs for x in row):
            raise ValueError('Incomplete recurrence resume')
        return outputs
    builder=GlobalProducers(store,())
    def accumulate(a,b,c):
        return builder.operation('FMA32(X999999900,X999999901,X999999902)',a,b,c) if contracted else builder.add(builder.multiply(a,b),c)
    def reduce(values):
        # Thirty-two sequential four-element chains; ascending butterfly.
        parts=[]
        for lane in range(32):
            acc='0.0'
            for i in range(4):acc=accumulate(*values[4*lane+i],acc)
            parts.append(acc)
        for shift in (1,2,4,8,16):
            old=parts[:]
            for lane in range(32-shift):parts[lane]=builder.add(old[lane],old[lane+shift])
        return parts[0]
    serial=store.serial
    try:
        store.db.execute('BEGIN IMMEDIATE')
        state=[['0.0']*128 for _ in range(value_heads*value_width)]
        outputs=[]
        for q,k,v,g,beta in positions:
            current=[]
            for head in range(value_heads):
                kh=head//(value_heads//key_heads)
                keys=k[kh*128:(kh+1)*128];queries=q[kh*128:(kh+1)*128]
                for dv in range(value_width):
                    row=head*value_width+dv
                    decayed=[builder.multiply(x,g[head]) for x in state[row]]
                    memory=reduce(tuple(zip(decayed,keys)))
                    difference=builder.operation('R32(X999999900 - X999999901)',v[row],memory)
                    delta=builder.multiply(difference,beta[head])
                    state[row]=[accumulate(key,delta,old) for key,old in zip(keys,decayed)]
                    out=reduce(tuple(zip(state[row],queries)))
                    current.append(builder.operation('RBF16(X999999900)',out))
            outputs.append(tuple(current))
        if include_final_state:outputs.append(tuple(x for row in state for x in row))
        store.db.execute('INSERT INTO stages VALUES (?,?,?)',(stage,signature,json.dumps(outputs)))
        store.db.commit()
        return tuple(outputs)
    except BaseException:
        store.db.rollback();store.serial=serial;raise

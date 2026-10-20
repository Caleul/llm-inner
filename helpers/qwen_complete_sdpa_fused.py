"""Automatic scalar expansion of g15s BF16 Steel attention, BQ32/BK16/WN2.

Native masks, split-head accumulation, fragment reductions and online
normalization remain ordered. Candidate lowering requires whole-model parity.
"""
import struct
import hashlib
import json
from pathlib import Path
from qwen_stream_projection import GlobalProducers


def row_reduce(builder,values,initial,group,operator):
    if len(values)!=16 or not 0<=group<4:raise ValueError('Native BK16 row fragment required')
    def op(a,b):
        return builder.add(a,b) if operator=='sum' else builder.operation('Max32(X999999900,X999999901)',a,b)
    result=initial
    for start in (0,8):
        pairs=[op(values[start+2*i],values[start+2*i+1]) for i in range(4)]
        quads=[op(pairs[i],pairs[i^1]) for i in range(4)]
        full=op(quads[group],quads[group^2])
        result=op(result,full)
    return result


def lower(store,q,k,v,*,query_heads,kv_heads,head_width,scale,causal):
    n=len(q)
    if not 2048<=n<262144 or (query_heads,kv_heads,head_width,scale,causal)!=(24,4,256,.0625,True):raise ValueError('Native g15s fused BF16 attention geometry required')
    if len(k)!=n or len(v)!=n or any(len(row)!=6144 for row in q) or any(len(row)!=1024 for row in (*k,*v)):raise ValueError('Complete causal Q/K/V required')
    builder=GlobalProducers(store,());minimum=repr(-3.4028234663852886e38)
    # Native float scale argument and float M_LOG2E_F constant.
    log2e=repr(struct.unpack('<f',struct.pack('<f',1.4426950408889634))[0])
    outputs=[]
    identity=hashlib.sha256(Path(__file__).read_bytes())
    for label,rows in (('q',q),('k',k),('v',v)):
        identity.update(label.encode())
        for values in rows:
            for value in values:identity.update(value.encode());identity.update(b'\0')
    signature=identity.hexdigest()
    qk_template='MMA8BF16('+','.join('X'+str(999999900+i) for i in range(19))+')'
    pv_template=qk_template.replace('MMA8BF16','MMA8F32BF16')
    with store.db:
        factor_scale=builder.operation('R32(X999999900*X999999901)',repr(scale),log2e)
    for query in range(n):
        row=[]
        # Native causal bound belongs to the complete BQ32 tile. It is
        # fixed here, rather than replaced by a different query-only bound.
        tile_end=min(n,((query//32)+1)*32)
        blocks=(tile_end+15)//16
        for head in range(24):
            stage=f'fused-sdpa:{signature}:q{query}:head{head}'
            previous=store.db.execute('SELECT signature,outputs FROM stages WHERE name=?',(stage,)).fetchone()
            if previous:
                values=json.loads(previous[1])
                if previous[0]!=signature or len(values)!=256 or any(not store.resolved(value) for value in values):raise ValueError('Fused SDPA resume provenance changed')
                row.extend(values);continue
            serial=store.serial
            try:
                store.db.execute('BEGIN IMMEDIATE')
                kv=head//6;result={}
                for half in range(2):
                    for group in range(4):
                        maximum=minimum;normalizer='0.0'
                        dimensions=[d for d in range(half*128,(half+1)*128) if (d%8)//2==group]
                        accumulators={d:'0.0' for d in dimensions}
                        for block in range(blocks):
                            scores=[]
                            for index in range(16):
                                key=block*16+index
                                if key>=n or key>query:scores.append(minimum);continue
                                halves=[]
                                for side in range(2):
                                    total='0.0'
                                    for start in range(side*128,(side+1)*128,8):
                                        total=builder.operation(qk_template,total,*q[query][head*256+start:head*256+start+8],*k[key][kv*256+start:kv*256+start+8],repr(float(query%8)),repr(float(key%8)))
                                    halves.append(total)
                                score=builder.add(halves[half],halves[1-half])
                                scores.append(builder.multiply(score,factor_scale))
                            updated=row_reduce(builder,scores,maximum,group,'max')
                            weights=[builder.operation('FastExp2_32(R32(X999999900-X999999901))',score,updated) for score in scores]
                            factor=builder.operation('FastExp2_32(R32(X999999900-X999999901))',maximum,updated)
                            total=row_reduce(builder,weights,'0.0',group,'sum')
                            normalizer=builder.operation('FMA32(X999999900,X999999901,X999999902)',normalizer,factor,total)
                            maximum=updated
                            for dimension in dimensions:
                                acc=builder.multiply(accumulators[dimension],factor)
                                for start in (0,8):
                                    vs=[v[block*16+i][kv*256+dimension] if block*16+i<n else '0.0' for i in range(start,start+8)]
                                    acc=builder.operation(pv_template,acc,*weights[start:start+8],*vs,repr(float(query%8)),repr(float(dimension%8)))
                                accumulators[dimension]=acc
                        for dimension in dimensions:
                            result[dimension]=builder.operation('RBF16(R32(X999999900/X999999901))',accumulators[dimension],normalizer)
                values=tuple(result[dimension] for dimension in range(256))
                store.db.execute('INSERT INTO stages VALUES (?,?,?)',(stage,signature,json.dumps(values)))
                store.db.commit();row.extend(values)
            except BaseException:
                store.db.rollback();store.serial=serial;raise
        outputs.append(tuple(row))
    return tuple(outputs)

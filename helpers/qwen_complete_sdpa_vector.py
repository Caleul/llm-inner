"""Expand the native GQA6 small-context vector attention into compiler state.

The 32 key workers and SIMD reductions are compile-time structures. Invalid
causal workers have their native initial accumulator, never a fake embedding.
Full-attention/fallback dispatches require their own producer generators.
"""
from qwen_stream_projection import GlobalProducers


def lower(store, q, k, v, *, query_heads, kv_heads, head_width, scale, causal):
    n=len(q)
    if not 1<=n<=5 or (query_heads,kv_heads,head_width,scale,causal)!=(24,4,256,.0625,True):
        raise ValueError('Native vector SDPA GQA6 geometry1..5 required')
    if len(k)!=n or len(v)!=n or any(len(row)!=6144 for row in q) or any(
        len(row)!=1024 for row in (*k,*v)):
        raise ValueError('Complete causal Q/K/V bindings required')
    builder=GlobalProducers(store,())
    minimum=repr(-3.4028234663852886e38)
    def maximum(a,b):
        return builder.operation('Piecewise((X999999901, X999999900 < X999999901), (X999999900, True))',a,b)
    def sum32(values):
        values=list(values)
        for shift in (1,2,4,8,16):
            previous=values[:]
            for lane in range(32-shift):
                values[lane]=builder.add(previous[lane],previous[lane+shift])
        return values[0]
    def max32(values):
        values=list(values)
        for shift in (1,2,4,8,16):
            previous=values[:]
            for lane in range(32-shift):
                values[lane]=maximum(previous[lane],previous[lane+shift])
        return values[0]
    outputs=[[] for _ in range(n)]
    with store.db:
        for query in range(n):
            for head in range(24):
                kv=head//6
                maxima=[minimum]*32
                sums=['0.0']*32
                workers={}
                for key in range(query+1):
                    lanes=[]
                    for lane in range(32):
                        score='0.0'
                        for offset in range(8):
                            dimension=lane*8+offset
                            scaled=builder.multiply(repr(scale),q[query][head*256+dimension])
                            score=builder.operation('FMA32(X999999900,X999999901,X999999902)',
                                scaled,k[key][kv*256+dimension],score)
                        lanes.append(score)
                    score=sum32(lanes)
                    updated=maximum(minimum,score)
                    difference=builder.operation('R32(X999999900 - X999999901)',minimum,updated)
                    factor=builder.operation('FastExp32(X999999900)',difference)
                    difference=builder.operation('R32(X999999900 - X999999901)',score,updated)
                    weight=builder.operation('FastExp32(X999999900)',difference)
                    maxima[key]=updated
                    sums[key]=builder.operation('FMA32(X999999900,X999999901,X999999902)','0.0',factor,weight)
                    workers[key]=(factor,weight)
                updated=max32(maxima)
                factors=[]
                for key in range(32):
                    difference=builder.operation('R32(X999999900 - X999999901)',maxima[key],updated)
                    factors.append(builder.operation('FastExp32(X999999900)',difference))
                denominator=sum32([builder.multiply(value,factor) for value,factor in zip(sums,factors)])
                for dimension in range(256):
                    contributions=[]
                    for key in range(32):
                        if key in workers:
                            first_factor,weight=workers[key]
                            initial=builder.multiply('0.0',first_factor)
                            acc=builder.operation('FMA32(X999999900,X999999901,X999999902)',
                                weight,v[key][kv*256+dimension],initial)
                        else:
                            acc='0.0'
                        contributions.append(builder.multiply(acc,factors[key]))
                    value=sum32(contributions)
                    value=builder.operation('Piecewise((X999999900, X999999901 == 0.0), (R32(X999999900 / X999999901), True))',
                                            value,denominator)
                    outputs[query].append(builder.operation('RBF16(X999999900)',value))
    return tuple(tuple(row) for row in outputs)

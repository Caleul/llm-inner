"""Automatic native fallback SDPA expansion for dense-wide score geometry.

This dispatch covers N6..2047; native fused schedules are
explicitly rejected, never replaced with this real-number equivalent route.
Native dot and MMA operations retain their numerical boundaries.
"""
from qwen_stream_projection import GlobalProducers
from qwen_complete_block_softmax import lower as block_softmax


def lower(store,q,k,v,*,query_heads,kv_heads,head_width,scale,causal):
    n=len(q)
    if not 6<=n<2048 or (query_heads,kv_heads,head_width,scale,causal)!=(24,4,256,.0625,True):raise ValueError('Fixed unfused SDPA N6..2047 required')
    if len(k)!=n or len(v)!=n or any(len(row)!=6144 for row in q) or any(len(row)!=1024 for row in (*k,*v)):raise ValueError('Complete causal Q/K/V required')
    b=GlobalProducers(store,());outputs=[[] for _ in q]
    masked=repr(-3.3895313892515355e38)
    def tree(values,operation,shifts=(1,2,4,8,16)):
        values=list(values)
        for shift in shifts:
            previous=values[:]
            for lane in range(32-shift):values[lane]=operation(previous[lane],previous[lane+shift])
        return values[0]
    dot='Dot4F32('+','.join('X'+str(999999900+i) for i in range(8))+')'
    mma='MMA8F32('+','.join('X'+str(999999900+i) for i in range(19))+')'
    with store.db:
        for query in range(n):
            for head in range(24):
                kv=head//6;scores=[]
                for key in range(n):
                    if key>query:scores.append(masked);continue
                    if n<16:
                        lanes=[]
                        for lane in range(32):
                            total='0.0'
                            for block in range(2):
                                start=(lane+block*32)*4
                                xs=[b.operation('RBF16(R32(X999999900*0.0625))',q[query][head*256+start+i]) for i in range(4)]
                                product=b.operation(dot,*k[key][kv*256+start:kv*256+start+4],*xs)
                                total=b.add(total,product)
                            lanes.append(total)
                        scores.append(b.operation('RBF16(X999999900)',tree(lanes,b.add,(16,8,4,2,1))))
                    else:
                        total='0.0'
                        for start in range(0,256,8):
                            xs=[b.operation('RBF16(R32(X999999900*0.0625))',q[query][head*256+start+i]) for i in range(8)]
                            total=b.operation(mma,total,*xs,*k[key][kv*256+start:kv*256+start+8],repr(float(query%8)),repr(float(key%8)))
                        scores.append(b.operation('RBF16(X999999900)',total))
                probabilities=block_softmax(b,scores)
                # Native dense value tile K16: real probability/value inputs
                # only; unused matrix components have literal neutral values.
                for dimension in range(256):
                    total='0.0'
                    for start in range(0,((n+15)//16)*16,8):
                        xs=[probabilities[index] if index<n else '0.0' for index in range(start,start+8)]
                        weights=[v[index][kv*256+dimension] if index<n else '0.0' for index in range(start,start+8)]
                        total=b.operation(mma,total,*xs,*weights,repr(float(query%8)),repr(float(dimension%8)))
                    outputs[query].append(b.operation('RBF16(X999999900)',total))
    return tuple(tuple(row) for row in outputs)

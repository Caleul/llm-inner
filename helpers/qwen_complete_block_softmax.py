"""Native precise BF16 block-softmax producers for every axis up to4096.

Compile-time reductions preserve native adjacent-four reads, SIMD order and
shared-memory second stage. This is not a model parity certificate.
"""

def lower(builder,scores):
    n=len(scores)
    if not 1<=n<=4096:raise ValueError('Native block-softmax axis1..4096 required')
    minimum=repr(-3.4028234663852886e38)
    negative_infinity=builder.operation('R32(X999999900*2.0)',minimum)
    def maximum(a,b):return builder.operation('Piecewise((X999999901,X999999900<X999999901),(X999999900,True))',a,b)
    def tree(values,operation):
        if len(values)!=32:raise ValueError('Complete native SIMD32 reduction required')
        values=list(values)
        for shift in (1,2,4,8,16):
            previous=values[:]
            for lane in range(32-shift):values[lane]=operation(previous[lane],previous[lane+shift])
        return values[0]
    groups=(n+127)//128
    local_max=[]
    for group in range(groups):
        lanes=[]
        for lane in range(32):
            total=minimum
            for offset in range(4):
                index=(group*32+lane)*4+offset
                total=maximum(total,scores[index] if index<n else negative_infinity)
            lanes.append(total)
        local_max.append(tree(lanes,maximum))
    maxval=tree(local_max+[negative_infinity]*(32-groups),maximum)
    local_sums=[];exponentials=[None]*n
    for group in range(groups):
        lanes=[]
        for lane in range(32):
            total='0.0'
            for offset in range(4):
                index=(group*32+lane)*4+offset
                difference=builder.operation('R32(X999999900-X999999901)',scores[index] if index<n else negative_infinity,maxval)
                value=builder.operation('FastExp32(X999999900)',difference)
                total=builder.add(total,value)
                if index<n:exponentials[index]=value
            lanes.append(total)
        local_sums.append(tree(lanes,builder.add))
    denominator=tree(local_sums+['0.0']*(32-groups),builder.add)
    inverse=builder.operation('R32(1.0/X999999900)',denominator)
    return tuple(builder.operation('RBF16(R32(X999999900*X999999901))',value,inverse) for value in exponentials)

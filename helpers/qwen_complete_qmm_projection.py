"""Compile fixed Q4 QMM schedules; native MMA boundaries await final admission.

No generic projection survives in the executable. Every weight and dependency
is substituted through CompileStore, including partition reduction boundaries.
This generator is not a whole-model numerical certificate.
"""
import hashlib
import json
from pathlib import Path
from qwen_stream_projection import GlobalProducers, literal, bf16_binding, coefficient_digest
from qwen_metal_unrolled_qmm import partitions


def reduce_partitions(builder, values):
    if not values:raise ValueError('Nonempty complete partition outputs required')
    if len(values)==1:return values[0]
    workers=min(8,len(values)) if len(values)<32 else 32
    totals=[]
    for worker in range(workers):
        total='0.0'
        for part in range(worker,len(values),workers):
            total=builder.operation('RBF16(R32(X999999900+X999999901))',values[part],total)
        totals.append(total)
    if len(values)<32:
        for worker in range(1,workers):
            totals[0]=builder.operation('RBF16(R32(X999999900+X999999901))',totals[worker],totals[0])
        return totals[0]
    for shift in (1,2,4,8,16):
        previous=totals[:]
        for lane in range(32-shift):totals[lane]=builder.add(previous[lane],previous[lane+shift])
    return builder.operation('RBF16(X999999900)',totals[0])


def lower(store,reader,name,inputs,plan,*,output_positions=None):
    expected=partitions(plan.width,plan.rows,plan.vectors)
    if plan.vectors<13 or plan.vector_tile!=32 or plan.partitions!=expected or plan.kind!=('qmm-splitk-bf16' if expected>1 else 'qmm-bf16'):
        raise ValueError('Actual fixed native QMM schedule required')
    if len(inputs)!=plan.vectors:raise ValueError('Original complete context length required')
    selected=tuple(range(plan.vectors)) if output_positions is None else tuple(output_positions)
    if not selected or len(set(selected))!=len(selected) or any(type(p) is not int or not 0<=p<plan.vectors for p in selected):
        raise ValueError('Selected outputs must belong to the original fixed batch')
    if any(len(inputs[position])!=plan.width for position in selected):
        raise ValueError('Complete selected head dependencies required')
    info=reader.tensors[name][2];prefix=name.removesuffix('.weight')
    if info['dtype']!='U32' or info['shape']!=[plan.rows,plan.width//8]:raise ValueError('Actual full Q4 matrix required')
    for suffix in ('.scales','.biases'):
        item=reader.tensors[prefix+suffix][2]
        if item['dtype']!='BF16' or item['shape']!=[plan.rows,plan.width//64]:raise ValueError('Actual affine group64 coefficients required')
    source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    signatures={}
    for position in selected:
        row=inputs[position]
        if any(not bf16_binding(store,value) for value in row):raise ValueError('Resolved BF16 QMM inputs required')
        signatures[position]=hashlib.sha256(json.dumps({'inputs':row,'source':source,'plan':vars(plan)},sort_keys=True).encode()).hexdigest()
    builder=GlobalProducers(store,());outputs={position:[] for position in selected};span=plan.width//expected
    template='MMA8F32('+','.join('X'+str(999999900+i) for i in range(19))+')'
    for output_row in range(plan.rows):
        coefficients=coefficient_digest(reader,name,output_row)
        for position in selected:
            row=inputs[position]
            stage=f'qmm:{name}:N{plan.vectors}:p{position}:row{output_row}'
            signature=hashlib.sha256((signatures[position]+coefficients).encode()).hexdigest()
            old=store.db.execute('SELECT signature,outputs FROM stages WHERE name=?',(stage,)).fetchone()
            if old:
                values=json.loads(old[1])
                if old[0]!=signature or len(values)!=1 or not store.resolved(values[0]):raise ValueError('QMM resume provenance changed')
                outputs[position].append(values[0]);continue
            serial=store.serial
            try:
                store.db.execute('BEGIN IMMEDIATE');partials=[]
                for part in range(expected):
                    total='0.0'
                    for start in range(part*span,(part+1)*span,8):
                        packed=reader.stored(name,output_row,start//8)
                        scale=literal(reader.stored(prefix+'.scales',output_row,start//64))
                        bias=literal(reader.stored(prefix+'.biases',output_row,start//64))
                        # Match quantized.h dequantize<float/bfloat, ..., 4>:
                        # the high nibble uses an explicit float s/16 boundary
                        # and the byte mask 0xf0. Shifting to an integer nibble
                        # changes the calculation for FTZ-scale edge cases.
                        high=builder.operation('R32(X999999900 / X999999901)',scale,'16.0')
                        weights=[]
                        for i in range(8):
                            mask=15 if i%2==0 else 240
                            coefficient=repr(float((packed>>(8*(i//2)))&mask))
                            multiplier=scale if i%2==0 else high
                            weights.append(builder.operation('RBF16(FMA32(X999999900,X999999901,X999999902))',multiplier,coefficient,bias))
                        total=builder.operation(template,total,*row[start:start+8],*weights,repr(float(position%8)),repr(float(output_row%8)))
                    partials.append(builder.operation('RBF16(X999999900)',total))
                value=reduce_partitions(builder,partials)
                store.db.execute('INSERT INTO stages VALUES (?,?,?)',(stage,signature,json.dumps([value])))
                store.db.commit();outputs[position].append(value)
            except BaseException:
                store.db.rollback();store.serial=serial;raise
    return tuple(tuple(outputs[position]) for position in selected)

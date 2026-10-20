"""Compile the native affine QMV-wide schedule into resolved scalar producers.

All matrix rows and context vectors are generated. The input-vector tile only
changes native scheduling, not the independent eight-lane arithmetic chain.
These producers require final numeric lowering and whole-model parity.
"""
import hashlib
import json
from pathlib import Path
from qwen_stream_projection import GlobalProducers, literal, bf16_binding, coefficient_digest


def lower(store, reader, name, inputs, plan, *, output_positions=None):
    if plan.kind!='affine-qmv-wide-f32-sub8-kl8' or plan.reduction_lanes!=8:
        raise ValueError('Actual affine QMV-wide numerical schedule required')
    if len(inputs)!=plan.vectors:
        raise ValueError('Original complete context length required')
    selected=tuple(range(plan.vectors)) if output_positions is None else tuple(output_positions)
    if not selected or len(set(selected))!=len(selected) or any(type(p) is not int or not 0<=p<plan.vectors for p in selected):
        raise ValueError('Selected outputs must belong to the original fixed batch')
    if any(len(inputs[position])!=plan.width for position in selected):
        raise ValueError('Complete selected head dependencies required')
    info=reader.tensors[name][2]
    if info['dtype']!='U32' or info['shape']!=[plan.rows,plan.width//8]:
        raise ValueError('Actual full projection matrix required')
    prefix=name.removesuffix('.weight')
    for suffix in ('.scales','.biases'):
        item=reader.tensors[prefix+suffix][2]
        if item['dtype']!='BF16' or item['shape']!=[plan.rows,plan.width//64]:
            raise ValueError('Actual affine group64 scale and bias required')
    source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    outputs={position:[] for position in selected}
    interfaces={}
    for position in selected:
        row=inputs[position]
        if any(not bf16_binding(store,value) for value in row):
            raise ValueError('All wide-QMV inputs must be resolved BF16 producers')
        interfaces[position]=hashlib.sha256(json.dumps({'inputs':row,'source':source,
            'fixedContext':plan.vectors,'vectorTile':plan.vector_tile},sort_keys=True).encode()).hexdigest()
    builder=GlobalProducers(store,())
    for output_row in range(plan.rows):
        coefficients=coefficient_digest(reader,name,output_row)
        for position in selected:
            row=inputs[position]
            stage=f'wide:{name}:N{plan.vectors}:p{position}:row{output_row}'
            signature=hashlib.sha256((interfaces[position]+coefficients).encode()).hexdigest()
            old=store.db.execute('SELECT signature,outputs FROM stages WHERE name=?',(stage,)).fetchone()
            if old:
                previous=json.loads(old[1])
                if old[0]!=signature or len(previous)!=1 or not store.resolved(previous[0]):
                    raise ValueError('Wide projection resume provenance changed')
                outputs[position].append(previous[0]);continue
            serial=store.serial
            try:
                store.db.execute('BEGIN IMMEDIATE')
                lanes=[]
                for lane in range(8):
                    total='0.0'
                    for group in range(lane,plan.width//64,8):
                        scale=literal(reader.stored(prefix+'.scales',output_row,group))
                        bias=literal(reader.stored(prefix+'.biases',output_row,group))
                        high=builder.operation('R32(X999999900 / X999999901)',scale,'16.0')
                        for sub in range(8):
                            start=group*64+sub*8
                            packed=reader.stored(name,output_row,start//8)
                            accumulator='0.0'
                            for offset in range(8):
                                shift=8*(offset//2)
                                mask=15 if offset%2==0 else 240
                                coefficient=repr(float((packed>>shift)&mask))
                                multiplier=scale if offset%2==0 else high
                                # Preserve native float dequantization; there is
                                # no BF16 cast of w_dq in this kernel family.
                                weight=builder.operation('FMA32(X999999900,X999999901,X999999902)',
                                                         multiplier,coefficient,bias)
                                accumulator=builder.operation('FMA32(X999999900,X999999901,X999999902)',
                                                              row[start+offset],weight,accumulator)
                            total=builder.add(total,accumulator)
                    lanes.append(total)
                for shift in (4,2,1):
                    previous=lanes[:]
                    for lane in range(8-shift):
                        lanes[lane]=builder.add(previous[lane],previous[lane+shift])
                value=builder.operation('RBF16(X999999900)',lanes[0])
                store.db.execute('INSERT INTO stages VALUES (?,?,?)',(stage,signature,json.dumps([value])))
                store.db.commit()
                outputs[position].append(value)
            except BaseException:
                store.db.rollback();store.serial=serial;raise
    return tuple(tuple(outputs[position]) for position in selected)

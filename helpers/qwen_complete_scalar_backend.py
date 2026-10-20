"""Connect the complete Qwen adapter to incremental scalar compiler producers.

Numerical schedules for batched projections and full attention are compile-time
lowerers. Missing coverage is an error; there is no reference execution,
activation replay, or QMV substitution fallback for a different batch schedule.
"""
import hashlib
import json
from pathlib import Path
from qwen_structural_inputs import ScalarInputs
from qwen_stream_projection import GlobalProducers, project, literal
from qwen_causal_convolution import convolution
from qwen_qk_normalization import normalize as normalize_qk
from qwen_gated_norm import normalize as normalize_gate
from qwen_delta_recurrence import recurrence
from qwen_head_rms import normalize as normalize_attention_head


class SelectedProjectionInputs:
    """Build-time sparse output dependency interface; missing rows are never zeros."""
    def __init__(self, positions, rows):
        self.positions=positions
        self.rows=dict(rows)
    def __len__(self):return self.positions
    def __getitem__(self, position):
        if position not in self.rows:
            raise ValueError("Unselected head row has no emitted producer")
        return self.rows[position]


class MissingNumericalSchedule(ValueError):
    pass


class CompleteScalarBackend:
    def __init__(self, store, schedules):
        self.store=store
        self.builder=GlobalProducers(store,())
        self.schedules=schedules
        self.positions=None

    def require_complete_schedule(self, architecture, positions):
        if self.positions is not None and self.positions!=positions:
            raise ValueError('Compiler backend cannot change its fixed context')
        if self.schedules is None:
            raise MissingNumericalSchedule('Complete fixed-context projection/full-attention schedule lowerers absent')
        # The schedule registry verifies producer identity, checkpoint geometry,
        # dtype/backend, and context. Its evidence is not whole-model admission.
        self.schedules.require(architecture,positions)
        self.positions=positions

    def _unary(self, template, rows):
        with self.store.db:
            return tuple(tuple(self.builder.operation(template,value) for value in row)
                         for row in rows)

    def _binary(self, template, left, right):
        if len(left)!=len(right) or any(len(a)!=len(b) for a,b in zip(left,right)):
            raise ValueError('Complete corresponding elementwise producers required')
        with self.store.db:
            return tuple(tuple(self.builder.operation(template,a,b) for a,b in zip(x,y))
                         for x,y in zip(left,right))

    def add_bf16(self, left, right):
        return self._binary('RBF16(R32(X999999900 + X999999901))',left,right)

    def swiglu_bf16(self, gate, up):
        # MLX dense MLP has a BF16 SiLU boundary before BF16 multiplication.
        activated=self._unary('SiluBF16(X999999900)',gate)
        return self._binary('RBF16(R32(X999999900 * X999999901))',activated,up)

    def project(self, reader, name, rows):
        if self.positions is None or len(rows)!=self.positions:
            raise ValueError('Projection requires the bound complete context')
        schedule=self.schedules.projection(reader,name,rows)
        if schedule=='qmv-fast-512/32/16-ascending-reduction':
            if self.positions!=1:
                raise MissingNumericalSchedule('QMV producer is not a batch-QMM certificate')
            output,_=project(self.store,reader,name,rows[0],bf16_inputs=True,
                             progress=getattr(self.store,'progress',None))
            return (output,)
        # This calls a producer generator at compile time, never a runtime
        # matrix kernel. It must incorporate weights and simplify each producer.
        return self.schedules.lower_projection(self.store,reader,name,rows,schedule)

    def project_last(self, reader, name, rows):
        """Prune other head outputs without changing the native batch plan."""
        if self.positions is None or len(rows)!=self.positions:
            raise ValueError('Last output requires the original complete batch')
        if self.positions==1:return self.project(reader,name,rows)[0]
        schedule=self.schedules.projection(reader,name,rows)
        outputs=self.schedules.lower_projection(self.store,reader,name,rows,schedule,
                                               output_positions=(self.positions-1,))
        if len(outputs)!=1:raise ValueError('Exactly one selected last-position output required')
        return outputs[0]

    def _reduce32(self, values):
        values=list(values)
        if len(values)!=32:
            raise ValueError('SIMD32 numerical reduction required')
        for shift in (1,2,4,8,16):
            previous=values[:]
            for lane in range(32-shift):
                values[lane]=self.builder.add(previous[lane],previous[lane+shift])
        return values[0]

    def rms(self, reader, name, rows, *, epsilon, output_positions=None):
        info=reader.tensors[name][2]
        width=info['shape'][0]
        if info['dtype']!='BF16' or width!=5120 or epsilon!=1e-6:
            raise ValueError('Actual hidden-width BF16 RMS geometry required')
        selected=tuple(range(len(rows))) if output_positions is None else tuple(output_positions)
        if not selected or len(set(selected))!=len(selected) or any(type(p) is not int or not 0<=p<len(rows) for p in selected):
            raise ValueError("Selected RMS positions must belong to the complete causal batch")
        # A terminal MLP row is already dependency-pruned at compile time.
        # Access only requested producers; missing positions are never zeros.
        checked=selected if isinstance(rows,SelectedProjectionInputs) else range(len(rows))
        if any(len(rows[position])!=width for position in checked):
            raise ValueError('Incomplete hidden RMS dependencies')
        outputs=[]
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        data,start,_=reader.tensors[name]
        coefficients=hashlib.sha256(data[start:start+width*2]).hexdigest()
        for position in selected:
            row=rows[position]
            interface=row.descriptor() if isinstance(row,ScalarInputs) else tuple(row)
            signature=hashlib.sha256(json.dumps({'inputs':interface,'weights':coefficients,
                'source':source,'epsilon':epsilon,'fixedContext':self.positions},sort_keys=True).encode()).hexdigest()
            stage=f'rms:{name}:N{self.positions}:p{position}'
            old=self.store.db.execute('SELECT signature,outputs FROM stages WHERE name=?',(stage,)).fetchone()
            if old:
                saved=json.loads(old[1])
                if old[0]!=signature or len(saved)!=width or any(not self.store.resolved(value) for value in saved):
                    raise ValueError('RMS resume provenance changed')
                outputs.append(tuple(saved));continue
            serial=self.store.serial
            try:
                self.store.db.execute('BEGIN IMMEDIATE')
                lanes=[]
                # Native1024 threads,4 adjacent reads, then the tail tile.
                # Missing tail lanes are reduction identities, never embeddings.
                for lane in range(1024):
                    acc='0.0'
                    for tile in range(0,width,4096):
                        for offset in range(4):
                            index=tile+lane*4+offset
                            if index<width:
                                value=row[index]
                                acc=self.builder.add(acc,self.builder.multiply(value,value))
                    lanes.append(acc)
                groups=[self._reduce32(lanes[start:start+32]) for start in range(0,1024,32)]
                total=self._reduce32(groups)
                mean=self.builder.operation('R32(X999999900 / X999999901)',total,repr(float(width)))
                inverse=self.builder.operation('RMSRSqrt32(X999999900)',self.builder.add(mean,self.builder.operation('R32(X999999900)',repr(epsilon))))
                result=[]
                for index,value in enumerate(row):
                    normalized=self.builder.operation('RBF16(X999999900)',self.builder.multiply(value,inverse))
                    weighted=self.builder.multiply(normalized,literal(reader.stored(name,index)))
                    result.append(self.builder.operation('RBF16(X999999900)',weighted))
                self.store.db.execute('INSERT INTO stages VALUES (?,?,?)',(stage,signature,json.dumps(result)))
                self.store.db.commit();outputs.append(tuple(result))
            except BaseException:
                self.store.db.rollback();self.store.serial=serial;raise
        return tuple(outputs)

    def rms_last(self, reader, name, rows, *, epsilon):
        if self.positions is None or len(rows)!=self.positions:
            raise ValueError("Last normalization requires the original complete causal batch")
        position=self.positions-1
        normalized=self.rms(reader,name,rows,epsilon=epsilon,output_positions=(position,))
        return SelectedProjectionInputs(self.positions,{position:normalized[0]})

    def terminal_mlp(self, reader, prefix, residual, architecture):
        """Emit only the reachable final MLP row with the original batch plan."""
        if self.positions is None or len(residual)!=self.positions:
            raise ValueError('Terminal MLP requires the original complete causal batch')
        position=self.positions-1
        normalized=self.rms_last(reader,prefix+'post_attention_layernorm.weight',
                                 residual,epsilon=architecture.epsilon)
        gate=self.project_last(reader,prefix+'mlp.gate_proj.weight',normalized)
        up=self.project_last(reader,prefix+'mlp.up_proj.weight',normalized)
        activated=self.swiglu_bf16((gate,),(up,))[0]
        if len(activated)!=architecture.intermediate:
            raise ValueError('Complete terminal MLP intermediate row required')
        selected=SelectedProjectionInputs(self.positions,{position:activated})
        down=self.project_last(reader,prefix+'mlp.down_proj.weight',selected)
        if len(down)!=architecture.hidden:
            raise ValueError('Complete terminal MLP hidden row required')
        output=self.add_bf16((residual[position],),(down,))[0]
        return SelectedProjectionInputs(self.positions,{position:output})

    def gated_delta(self, reader, prefix, rows, architecture):
        qkv=self.project(reader,prefix+'in_proj_qkv.weight',rows)
        z=self.project(reader,prefix+'in_proj_z.weight',rows)
        b=self.project(reader,prefix+'in_proj_b.weight',rows)
        a=self.project(reader,prefix+'in_proj_a.weight',rows)
        causal=convolution(self.store,reader,prefix+'conv1d.weight',qkv)
        key=architecture.key_heads*architecture.key_width
        positions=[]
        for position, values in enumerate(causal):
            q,k=normalize_qk(self.store,values[:key],values[key:2*key],
                             heads=architecture.key_heads,width=architecture.key_width)
            decay=[];beta=[]
            with self.store.db:
                for head in range(architecture.value_heads):
                    shifted=self.builder.operation('RBF16(X999999900)',
                        self.builder.add(a[position][head],literal(reader.stored(prefix+'dt_bias',head))))
                    soft=self.builder.operation('SoftplusBF16(X999999900)',shifted)
                    rate=self.builder.operation('Exp32(X999999900)',literal(reader.stored(prefix+'A_log',head)))
                    negative=self.builder.operation('R32(-X999999900)',rate)
                    decay.append(self.builder.operation('Exp32(X999999900)',self.builder.multiply(negative,soft)))
                    beta.append(self.builder.operation('SigmoidBF16(X999999900)',b[position][head]))
            positions.append((q,k,values[2*key:],tuple(decay),tuple(beta)))
        out=recurrence(self.store,positions,key_heads=architecture.key_heads,
                       value_heads=architecture.value_heads,value_width=architecture.value_width)
        gated=[]
        for position,values in enumerate(out):
            norm=normalize_gate(self.store,reader,prefix+'norm.weight',values,
                                heads=architecture.value_heads,width=architecture.value_width)
            # precise_swiglu converts gate and normalized values to F32 before
            # SiLU/product; only the final result is BF16. Do not reuse BF16 SiLU.
            with self.store.db:
                row=[]
                for gate,value in zip(z[position],norm):
                    negative=self.builder.operation('R32(-X999999900)',gate)
                    exp=self.builder.operation('Exp32(X999999900)',negative)
                    denominator=self.builder.add('1.0',exp)
                    sigmoid=self.builder.operation('R32(X999999900 / X999999901)','1.0',denominator)
                    silu=self.builder.multiply(gate,sigmoid)
                    row.append(self.builder.operation('RBF16(X999999900)',self.builder.multiply(silu,value)))
                gated.append(tuple(row))
        return self.project(reader,prefix+'out_proj.weight',tuple(gated))

    def full_attention(self, reader, prefix, rows, architecture):
        projected=self.project(reader,prefix+'q_proj.weight',rows)
        keys=self.project(reader,prefix+'k_proj.weight',rows)
        values=self.project(reader,prefix+'v_proj.weight',rows)
        queries=[];gates=[];normalized_keys=[]
        width=architecture.head_width
        for position,row in enumerate(projected):
            if len(row)!=2*architecture.query_heads*width:
                raise ValueError('Complete interleaved query/gate projection required')
            query=[];gate=[]
            # Native reshape(...,num_heads,2*head_dim), then split within
            # each head. A split of the flat vector into equal halves is wrong.
            for head in range(architecture.query_heads):
                start=2*head*width
                query.extend(row[start:start+width])
                gate.extend(row[start+width:start+2*width])
            queries.append(normalize_attention_head(self.store,reader,prefix+'q_norm.weight',
                query,heads=architecture.query_heads,width=width,epsilon=architecture.epsilon))
            normalized_keys.append(normalize_attention_head(self.store,reader,prefix+'k_norm.weight',
                keys[position],heads=architecture.kv_heads,width=width,epsilon=architecture.epsilon))
            gates.append(tuple(gate))
        queries=self.schedules.lower_rope(self.store,tuple(queries),
            heads=architecture.query_heads,head_width=width,rotary_width=64,theta=1e7)
        keys=self.schedules.lower_rope(self.store,tuple(normalized_keys),
            heads=architecture.kv_heads,head_width=width,rotary_width=64,theta=1e7)
        attention=self.schedules.lower_sdpa(self.store,queries,keys,values,
            query_heads=architecture.query_heads,kv_heads=architecture.kv_heads,
            head_width=width,scale=width**-.5,causal=True)
        sigmoid=self._unary('SigmoidBF16(X999999900)',tuple(gates))
        gated=self._binary('RBF16(R32(X999999900 * X999999901))',attention,sigmoid)
        return self.project(reader,prefix+'o_proj.weight',gated)

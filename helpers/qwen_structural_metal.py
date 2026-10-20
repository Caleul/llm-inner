"""Emit closed scalar JSON producers as specialized Metal functions.

This backend retains native F32/BF16 math boundaries. It does not admit
numerical equivalence: whole-executable reference comparisons remain required.
Every generated entry receives embeddings and defines its own entire closure.
"""
import struct
from pathlib import Path
from qwen_structural_compiler import bridge,literal_value,literal
from qwen_structural_inputs import decode
from qwen_structural_rust import names,validate


class MetalExpression:
    def __init__(self,inputs,bindings,write,constant_pool=None):
        self.inputs=decode(inputs);self.bindings=bindings;self.write=write;self.serial=0;self.constant_pool=constant_pool;self.emitted_literal_occurrences=0

    def temporary(self,dtype,text):
        name='t'+str(self.serial);self.serial+=1
        self.write(f'{dtype} {name}={text};')
        return name

    def f32(self,text):
        value=self.temporary('float',text)
        word=self.temporary('uint',f'as_type<uint>({value})')
        return self.temporary('float',f'as_type<float>((({word}&0x7fffffffu)>0x7f800000u)?0x7fc00000u:((({word}&0x7fffffffu)<0x00800000u)?({word}&0x80000000u):{word}))')

    def bf16(self,text):
        word=self.temporary('uint',f'as_type<uint>({text})')
        return self.temporary('float',f'as_type<float>((({word}&0x7fffffffu)>0x7f800000u)?0x7fc00000u:((({word}&0x7fffffffu)<0x00800000u)?({word}&0x80000000u):(({word}+0x7fffu+(({word}>>16)&1u))&0xffff0000u)))')

    def sigmoid(self,x):
        exponential=self.bf16(self.f32(f'metal::precise::exp(metal::abs({x}))'))
        denominator=self.bf16(self.f32(f'1.0f+{exponential}'))
        reciprocal=self.bf16(self.f32(f'1.0f/{denominator}'))
        return self.bf16(self.f32(f'{x}<0.0f?{reciprocal}:1.0f-{reciprocal}'))

    def softplus(self,x):
        word=self.temporary('uint',f'as_type<uint>({x})');m=self.temporary('uint',f'{word}&0x7fffffffu')
        result=self.temporary('float','0.0f')
        self.write(f'if({m}>0x7f800000u){{{result}=as_type<float>(0x7fc00000u);}}')
        self.write(f'else if({m}==0x7f800000u){{{result}=({word}&0x80000000u)?0.0f:INFINITY;}}else{{')
        exponential=self.bf16(self.f32(f'metal::precise::exp(-metal::abs({x}))'))
        p=self.f32(f'1.0f+{exponential}')
        logarithm=self.temporary('float','0.0f')
        self.write(f'if({p}==INFINITY){{{logarithm}=INFINITY;}}else if({p}==1.0f){{{logarithm}={exponential};}}else{{')
        log=self.f32(f'metal::log({p})');difference=self.f32(f'{p}-1.0f')
        quotient=self.f32(f'{log}/{difference}');product=self.f32(f'{exponential}*{quotient}')
        self.write(f'{logarithm}={product};}}')
        rounded=self.bf16(logarithm)
        value=self.bf16(self.f32(f'({x}>0.0f?{x}:0.0f)+{rounded}'))
        self.write(f'{result}={value};}}')
        return result

    def emit(self,node,*,rounded=False):
        bridge(node)
        kind=node['kind']
        if kind=='literal':
            if node['dtype']=='bool':return 'true' if literal_value(node) else 'false'
            if node['dtype']!='f64':raise ValueError('Word envelopes require separate native admission')
            value=literal_value(node)
            try:word=struct.unpack('<I',struct.pack('<f',value))[0]
            except OverflowError:raise ValueError('Literal outside F32 native domain')
            exact=struct.unpack('<f',struct.pack('<I',word))[0]
            if not rounded and exact!=value:raise ValueError('Unrounded F64 literal cannot become Metal float')
            self.emitted_literal_occurrences+=1
            if self.constant_pool is not None:
                return f'as_type<float>(compiled_constants[{self.constant_pool.word(word)}u])'
            return f'as_type<float>(0x{word:08x}u)'
        if kind in ('input','local'):
            name=node['name']
            if name in self.inputs:return f'input[{self.inputs.index(name)}]'
            if name not in self.bindings:raise ValueError('Unresolved native producer')
            return 'v'+name[1:]
        if kind=='binary':
            if not rounded:
                def constant(value):
                    if value['kind']=='literal' and value['dtype']=='f64':return literal_value(value)
                    if value['kind']=='binary' and value['dtype']=='f64':
                        a,b=(constant(arg) for arg in value['args'])
                        if a is None or b is None:return None
                        return {'add':lambda:a+b,'sub':lambda:a-b,'mul':lambda:a*b,'div':lambda:a/b}[value['operator']]()
                    return None
                value=constant(node)
                if value is None:raise ValueError('Unrounded F64 arithmetic cannot become Metal float')
                # The literal path admits only finite, exactly representable
                # F32 values and retains the F64 signed-zero result.
                return self.emit(literal(value))
            left,right=(self.emit(arg) for arg in node['args'])
            operator={'add':'+','sub':'-','mul':'*','div':'/'}[node['operator']]
            return f'({left}{operator}{right})'
        if kind=='neg':return '(-'+self.emit(node['arg'])+')'
        if kind=='compare':
            left,right=(self.emit(arg) for arg in node['args'])
            operator={'lt':'<','le':'<=','gt':'>','ge':'>=','eq':'==','ne':'!='}[node['operator']]
            return f'({left}{operator}{right})'
        if kind=='logical':
            args=[self.emit(arg) for arg in node['args']]
            return '(!'+args[0]+')' if node['operator']=='not' else '('+('&&' if node['operator']=='and' else '||').join(args)+')'
        if kind=='branch':
            result=self.temporary('bool' if node['dtype']=='bool' else 'float','false' if node['dtype']=='bool' else '0.0f')
            for index,arm in enumerate(node['arms']):
                if index==len(node['arms'])-1:self.write('else{' if index else '{')
                else:
                    self.write(('else{' if index else '{'))
                    condition=self.emit(arm['condition']);self.write(f'if({condition}){{')
                value=self.emit(arm['value'],rounded=rounded);self.write(f'{result}={value};}}')
            self.write('}'*(len(node['arms'])-1))
            return result
        if kind!='numeric':raise ValueError('Unlowered native JSON operation: '+kind)
        operator=node['operator']
        if operator=='R32':return self.f32(self.emit(node['args'][0],rounded=True))
        if operator=='RBF16':return self.bf16(self.emit(node['args'][0]))
        args=[self.emit(arg) for arg in node['args']]
        if operator in ('MMA8F32','MMA8BF16','MMA8F32BF16'):
            # Preserve native eight-term MMA, including physical fragment
            # coordinates. All scalar producers are uniform within this SIMD.
            row,col=(int(literal_value(arg)) for arg in node['args'][-2:])
            atype='simdgroup_matrix<bfloat,8,8>' if operator=='MMA8BF16' else 'simdgroup_float8x8'
            btype='simdgroup_float8x8' if operator=='MMA8F32' else 'simdgroup_matrix<bfloat,8,8>'
            a=self.temporary(atype,atype+('(bfloat(0.0f))' if operator=='MMA8BF16' else '(0.0f)'))
            b=self.temporary(btype,btype+('(0.0f)' if operator=='MMA8F32' else '(bfloat(0.0f))'))
            c=self.temporary('simdgroup_float8x8','simdgroup_float8x8(0.0f)')
            xs='t'+str(self.serial);self.serial+=1
            ws='t'+str(self.serial);self.serial+=1
            self.write('float '+xs+'[8]={'+','.join(args[1:9])+'};')
            self.write('float '+ws+'[8]={'+','.join(args[9:17])+'};')
            fm='((lane/4u)&4u)+((lane/2u)%4u)'
            fn='(((lane/4u)&2u)*2u+(lane%2u)*2u)'
            for slot in (0,1):
                av=f'({fm}=={row}u)?{xs}[{fn}+{slot}u]:0.0f'
                bv=f'({fn}+{slot}u=={col}u)?{ws}[{fm}]:0.0f'
                if operator=='MMA8BF16':
                    av='as_type<bfloat>(ushort(as_type<uint>('+self.bf16(av)+')>>16))'
                if operator!='MMA8F32':
                    bv='as_type<bfloat>(ushort(as_type<uint>('+self.bf16(bv)+')>>16))'
                self.write(f'{a}.thread_elements()[{slot}]={av};')
                self.write(f'{b}.thread_elements()[{slot}]={bv};')
                self.write(f'{c}.thread_elements()[{slot}]=({fm}=={row}u&&{fn}+{slot}u=={col}u)?{args[0]}:0.0f;')
            self.write(f'simdgroup_multiply_accumulate({c},{a},{b},{c});')
            owner=next(lane for lane in range(32) if ((lane//4)&4)+(lane//2)%4==row and ((lane//4)&2)*2+(lane%2)*2==col-col%2)
            return self.temporary('float',f'simd_shuffle({c}.thread_elements()[{col%2}],{owner}u)')
        if operator=='Dot4F32':return self.f32('metal::dot(float4('+','.join(args[:4])+'),float4('+','.join(args[4:])+'))')
        if operator=='FMA32':return self.f32('metal::fma('+','.join(args)+')')
        if operator=='Exp32':return self.f32(f'metal::precise::exp({args[0]})')
        if operator=='Max32':return self.temporary('float','metal::max('+','.join(args)+')')
        if operator=='FastExp2_32':return self.f32(f'metal::fast::exp2({args[0]})')
        if operator=='FastExp32':return self.f32(f'metal::fast::exp({args[0]})')
        if operator=='RMSRSqrt32':return self.f32(f'metal::precise::rsqrt({args[0]})')
        if operator in ('RMSRoot32','sqrt'):return self.f32(f'metal::precise::sqrt({args[0]})')
        if operator=='SigmoidBF16':return self.sigmoid(args[0])
        if operator=='SiluBF16':return self.bf16(self.f32(f'{args[0]}*{self.sigmoid(args[0])}'))
        if operator=='SoftplusBF16':return self.softplus(args[0])
        if operator=='MetalPackedProduct':
            divisor,coefficient=(literal_value(arg) if arg['kind']=='literal' else None for arg in node['args'][1:])
            if divisor not in (16,256,4096) or coefficient not in range(16):raise ValueError('Uncertified packed geometry')
            threshold=struct.unpack('<I',struct.pack('<f',divisor*2.0**-126))[0]
            word=self.temporary('uint',f'as_type<uint>({args[0]})')
            operand=self.temporary('float',f'as_type<float>((({word}&0x7fffffffu)<0x{threshold:08x}u)?({word}&0x80000000u):{word})')
            return self.f32(f'{operand}*{args[2]}')
        raise ValueError('Unlowered native numerical operator: '+operator)


def emit_lines(document,positions,*,constant_pool=None):
    if type(positions) is not int or not 1<=positions<262144:raise ValueError('Fixed complete context entry required')
    validate(document,allow_numeric=True)
    provenance=document.get('provenance',{})
    if provenance.get('provenance',provenance).get('dtype')!='BF16':raise ValueError('Actual BF16 embedding provenance required')
    definitions=document['definitions'];outputs=document['outputs']
    yield '#include <metal_stdlib>\nusing namespace metal;'
    from itertools import chain
    for coordinate,selected in chain(((-1,outputs),),((index,[output]) for index,output in enumerate(outputs))):
        symbol=f'qwen_N{positions}_all' if coordinate<0 else f'qwen_N{positions}_logit_{coordinate}'
        yield f'kernel void {symbol}(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],{"device const uint* compiled_constants [[buffer(2)]]," if constant_pool is not None else ""}uint lane [[thread_index_in_simdgroup]]){{'
        needed=set().union(*(names(output) for output in selected));kept=[]
        for definition in reversed(definitions):
            if definition['name'] in needed:kept.append(definition);needed.update(names(definition['expression']))
        bindings={};lines=[];expression=MetalExpression(document['inputs'],bindings,lines.append,constant_pool)
        for definition in reversed(kept):
            node=definition['expression'];value=expression.emit(node)
            yield from lines;lines.clear()
            dtype='bool' if node['dtype']=='bool' else 'float'
            yield f'{dtype} v{definition["name"][1:]}={value};'
            bindings[definition['name']]=node['dtype']
        for index,output in enumerate(selected):
            value=expression.emit(output);yield from lines;lines.clear()
            yield f'if(lane==0u)output[{index}]={value};'
        yield '}'


def write(path,document,positions):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as stream:
        for line in emit_lines(document,positions):stream.write(line+'\n')
    temporary.replace(path)
    return {'bytes':path.stat().st_size,'fixedContext':positions,
            'independentFunctions':len(document['outputs']),'wholeModelParity':False,
            'nativeMathEmissionOnly':True,'threadsPerThreadgroup':32,'requiredCompileOptions':['-fno-fast-math','-ffp-contract=off']}


def write_from_store(database,outputs,path,positions,*,constant_pool=None,shared_frontier=None):
    """Stream each entry's reachable typed producers from a pinned SQLite view.

    Reachability and binding checks use disk-backed tables. No complete graph
    or independent-function collection is materialized in Python memory.
    """
    import json
    import sqlite3
    from itertools import chain
    from direct_sympy_strings import syntax
    from qwen_structural_compiler import restore
    database=Path(database).resolve();path=Path(path)
    db=sqlite3.connect(database.as_uri()+'?mode=ro',uri=True)
    db.execute('PRAGMA cache_size=-32768');db.execute('PRAGMA temp_store=FILE');db.execute('BEGIN')
    try:
        metadata=json.loads(db.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])
        provenance=metadata['provenance']
        if metadata['version']!=2 or provenance.get('dtype')!='BF16' or provenance.get('fixedContext')!=positions:
            raise ValueError('Exact fixed-context typed BF16 compiler provenance required')
        if type(positions) is not int or not 1<=positions<262144:raise ValueError('Complete context domain required')
        inputs=decode(metadata['inputs'])
        offset=inputs.maximum if hasattr(inputs,'maximum') else max((int(name[1:]) for name in inputs),default=0)
        outputs=tuple(outputs)
        if not outputs:raise ValueError('All-logit outputs required')
        def typed(text):
            node=restore(syntax(text))
            def mark(value):
                if isinstance(value,dict):
                    if value.get('kind')=='input' and value['name'] not in inputs:value['kind']='local'
                    for child in value.values():mark(child)
                elif isinstance(value,list):
                    for child in value:mark(child)
            mark(node);return node
        selected_outputs=tuple(typed(value) for value in outputs)
        frontier=tuple(dict.fromkeys(shared_frontier or ()))
        frontier_nodes=tuple(typed(value) for value in frontier)
        if any(node['kind']!='local' or node['dtype']!='f64' for node in frontier_nodes):
            raise ValueError('Shared frontier requires resolved scalar producers')
        shared_enabled=False
        db.execute('CREATE TEMP TABLE metal_reachable(id INTEGER PRIMARY KEY,visited INTEGER NOT NULL DEFAULT 0)')
        db.execute('CREATE INDEX temp.metal_pending ON metal_reachable(visited,id)')
        def producer(name,consumer):
            if name in inputs:return None
            if not name.startswith('X') or not name[1:].isdigit():raise ValueError('External scalar dependency')
            ident=int(name[1:])-offset
            if not 0<ident<consumer:raise ValueError('Future or missing native producer')
            row=db.execute('SELECT structured FROM producers WHERE id=?',(ident,)).fetchone()
            if row is None:raise ValueError('Unresolved native producer')
            return ident,json.loads(row[0])
        maximum=(db.execute('SELECT MAX(id) FROM producers').fetchone()[0] or 0)+1
        class Bindings:
            consumer=maximum
            def __contains__(self,name):return producer(name,self.consumer) is not None
        bindings=Bindings()
        def validate_node(node,consumer):
            bridge(node)
            def check(value):
                if isinstance(value,dict):
                    if value.get('kind')=='input':
                        if value['name'] not in inputs or value['dtype']!='f64':raise ValueError('External or mistyped embedding')
                    if value.get('kind')=='local':
                        found=producer(value['name'],consumer)
                        if found is None or found[1]['dtype']!=value['dtype']:raise ValueError('Mistyped resolved producer')
                    for child in value.values():check(child)
                elif isinstance(value,list):
                    for child in value:check(child)
            check(node)
        def add(node,consumer):
            validate_node(node,consumer)
            for name in names(node):
                found=producer(name,consumer)
                if found and not (shared_enabled and name in frontier):
                    db.execute('INSERT OR IGNORE INTO metal_reachable(id) VALUES (?)',(found[0],))
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix(path.suffix+'.tmp')
        total=0;entries=0;literal_occurrences=0
        with temporary.open('w') as stream:
            stream.write('#include <metal_stdlib>\nusing namespace metal;\n')
            def line(text):stream.write(text+'\n')
            shared_occurrences=0
            if frontier:
                for node in frontier_nodes:add(node,maximum)
                while True:
                    pending=db.execute('SELECT id FROM metal_reachable WHERE visited=0 LIMIT 256').fetchall()
                    if not pending:break
                    for ident, in pending:
                        node=json.loads(db.execute('SELECT structured FROM producers WHERE id=?',(ident,)).fetchone()[0])
                        add(node,ident);db.execute('UPDATE metal_reachable SET visited=1 WHERE id=?',(ident,))
                line(f'struct Shared_N{positions}{{')
                for index in range(len(frontier)):line(f'float f{index};')
                line('};')
                line(f'__attribute__((noinline)) Shared_N{positions} shared_N{positions}(device const float* input,{"device const uint* compiled_constants," if constant_pool is not None else ""}uint lane){{')
                emitter=MetalExpression(inputs,bindings,line,constant_pool)
                for ident,structured in db.execute('SELECT p.id,p.structured FROM producers p JOIN metal_reachable r ON r.id=p.id ORDER BY p.id'):
                    bindings.consumer=ident;node=json.loads(structured);validate_node(node,ident)
                    value=emitter.emit(node);dtype='bool' if node['dtype']=='bool' else 'float'
                    line(f'{dtype} v{offset+ident}={value};');total+=1;shared_occurrences+=1
                bindings.consumer=maximum;line(f'Shared_N{positions} result;')
                for index,node in enumerate(frontier_nodes):line(f'result.f{index}={emitter.emit(node)};')
                line('return result;}')
                literal_occurrences+=emitter.emitted_literal_occurrences
                shared_enabled=True
            for coordinate,selected in chain(((-1,selected_outputs),),((index,(output,)) for index,output in enumerate(selected_outputs))):
                db.execute('DELETE FROM metal_reachable')
                for output in selected:add(output,maximum)
                while True:
                    pending=db.execute('SELECT id FROM metal_reachable WHERE visited=0 LIMIT 256').fetchall()
                    if not pending:break
                    for ident, in pending:
                        node=json.loads(db.execute('SELECT structured FROM producers WHERE id=?',(ident,)).fetchone()[0])
                        add(node,ident);db.execute('UPDATE metal_reachable SET visited=1 WHERE id=?',(ident,))
                symbol=f'qwen_N{positions}_all' if coordinate<0 else f'qwen_N{positions}_logit_{coordinate}'
                line(f'kernel void {symbol}(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],{"device const uint* compiled_constants [[buffer(2)]]," if constant_pool is not None else ""}uint lane [[thread_index_in_simdgroup]]){{')
                if frontier:
                    line(f'auto common=shared_N{positions}(input,{"compiled_constants," if constant_pool is not None else ""}lane);')
                    for index,name in enumerate(frontier):line(f'float v{name[1:]}=common.f{index};')
                emitter=MetalExpression(inputs,bindings,line,constant_pool)
                cursor=db.execute('SELECT p.id,p.structured FROM producers p JOIN metal_reachable r ON r.id=p.id ORDER BY p.id')
                for ident,structured in cursor:
                    bindings.consumer=ident;node=json.loads(structured);validate_node(node,ident)
                    value=emitter.emit(node)
                    dtype='bool' if node['dtype']=='bool' else 'float'
                    line(f'{dtype} v{offset+ident}={value};');total+=1
                bindings.consumer=maximum
                for index,output in enumerate(selected):
                    value=emitter.emit(output);line(f'if(lane==0u)output[{index}]={value};')
                line('}');entries+=1;literal_occurrences+=emitter.emitted_literal_occurrences
        temporary.replace(path)
        return {'fixedContext':positions,'originalInputs':len(inputs),'independentFunctions':len(outputs),
                'requiresCompiledConstantsBuffer':constant_pool is not None,
                'entries':entries,'emittedProducerOccurrences':total,
                'sharedClosedProducerFunctionEmitted':bool(frontier),'sharedFrontierScalars':len(frontier),
                'sharedProducerOccurrences':shared_occurrences,'externalActivationInterface':False,
                'emittedNumericLiteralOccurrences':literal_occurrences,
                'literalOccurrencesTimes4Bytes':literal_occurrences*4,'bytes':path.stat().st_size,
                'wholeModelParity':False,'nativeMathEmissionOnly':True,'threadsPerThreadgroup':32,
                'requiredCompileOptions':['-fno-fast-math','-ffp-contract=off']}
    finally:db.close()

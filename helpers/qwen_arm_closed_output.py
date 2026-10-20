"""Build-time scalar lowering to embedded ARM64 arithmetic in each Rust body.

No runtime helper calls, external weights, layer executor, or graph dispatch.
Each function owns its fixed local scalar storage. Numerical admission requires
native executable replay; only Apple ARM64 is supported by this candidate.
"""
import ast
import hashlib
import json
import re
import struct
import os
import tempfile
import subprocess
from pathlib import Path
from direct_sympy_strings import syntax
from direct_sympy_scalar import dependencies
from qwen_inline_math import MathInliner
from qwen_metal_scalar_expression import branchless_rounding_source, packed_overflow_threshold
from qwen_scalar_rust import rms_inverse_root_body, rms_root_body
from qwen_silu_scalar import silu_body
from qwen_softplus_scalar import softplus_body


SIGNATURES={
 'metal_add':2,'metal_sub':2,'metal_mul':2,'metal_div':2,'metal_fma':3,
 'metal_bf16':1,'metal_packed_product':3,'metal_packed_accumulate':5,
 'rounded_f32':1,'inverse_root':1,'root':1,'sigmoid':1,'silu':1,'softplus':1,
}


HARDWARE_MATH={
 'metal_add':['fcvt s0, d0','fcvt s1, d1','fadd s0, s0, s1','fcvt d0, s0'],
 'metal_sub':['fcvt s0, d0','fcvt s1, d1','fsub s0, s0, s1','fcvt d0, s0'],
 'metal_mul':['fcvt s0, d0','fcvt s1, d1','fmul s0, s0, s1','fcvt d0, s0'],
 'metal_div':['fcvt s0, d0','fcvt s1, d1','fdiv s0, s0, s1','fcvt d0, s0'],
 'metal_fma':['fcvt s0, d0','fcvt s1, d1','fcvt s2, d2','fmadd s0, s0, s1, s2','fcvt d0, s0'],
 'rounded_f32':['fcvt s0, d0','fcvt d0, s0'],
}


def templates(directory):
    source=branchless_rounding_source()+rms_inverse_root_body()+rms_root_body()+silu_body()+softplus_body()
    inliner=MathInliner(source)
    wrappers=[]
    for name,count in SIGNATURES.items():
        args=[f'a{i}' for i in range(count)]
        if name=='rounded_f32':expr='metal_f32(a0 as f32) as f64'
        elif name=='inverse_root':expr='rms_inverse_root(a0 as f32) as f64'
        elif name=='root':expr='rms_root(a0 as f32) as f64'
        elif name=='sigmoid':expr='qwen_sigmoid_bf16(a0 as f32) as f64'
        elif name=='silu':expr='qwen_silu_bf16(a0 as f32) as f64'
        elif name=='softplus':expr='qwen_softplus_bf16(a0 as f32) as f64'
        else:expr=name+'('+','.join(args)+')'
        wrappers.append('#[no_mangle]\npub fn qwm_'+name+'('+','.join(a+':f64' for a in args)+')->f64{'+inliner.expression(expr)+'}')
    path=directory/'math-templates.rs';path.write_text('#![allow(warnings)]\n'+'\n'.join(wrappers))
    assembly=path.with_suffix('.s')
    subprocess.run(['rustc','--edition=2021','--crate-type=lib','--emit=asm','-C','opt-level=3',
                    '-C','panic=abort',str(path),'-o',str(assembly)],check=True,capture_output=True)
    text=assembly.read_text();result={}
    for name in SIGNATURES:
        match=re.search(r'^_qwm_'+name+r':\n(.*?)(?=^\s*\.globl|^\s*\.subsections_via_symbols|\Z)',text,re.M|re.S)
        if match is None:raise ValueError('Missing retained primitive '+name)
        lines=[]
        for line in match[1].splitlines():
            stripped=line.strip()
            if not stripped or stripped.startswith(('.', ';')):continue
            if re.search(r'\b(?:bl|blr|adrp|sp|x(?:1[89]|2[0-9]|30)|w(?:1[89]|2[0-9]|30)|d(?:[89]|1[0-5]))\b',stripped):
                raise ValueError('External call, data, stack, or reserved register in primitive: '+stripped)
            if re.search(r'\b_qwm_|@PAGE|LCPI',stripped):raise ValueError('External primitive symbol')
            lines.append(stripped)
        if not any(line=='ret' for line in lines):raise ValueError('Primitive has no return')
        result[name]=lines
    return result,hashlib.sha256(path.read_bytes()).hexdigest()


class Lowering:
    def __init__(self,stream,inputs,definitions,math,prefix,*,recycle=False,hardware_boundaries=False):
        self.stream=stream;self.inputs={n:i for i,n in enumerate(inputs)}
        self.locals={} if recycle else {n:i for i,n in enumerate(definitions)};self.math=math;self.prefix=prefix
        self.next=len(self.locals);self.peak=self.next;self.free=[];self.serial=0
        self.hardware_boundaries=hardware_boundaries;self.hardware_mode=False
        # Every mathematical result uses an explicit RN environment, not
        # the caller's mutable floating-point control state. Restore the
        # original state after the complete function body.
        self.write('mrs x23, fpcr');self.write('mov x25, #0');self.write('msr fpcr, x25')
        if hardware_boundaries:self.write('mov x24, #0x3000000')
    def write(self,line):self.stream.write(line+'\n')
    def allocate(self):
        if self.free:return self.free.pop()
        value=self.next;self.next+=1;self.peak=max(self.peak,self.next);return value
    def integer(self,register,value):
        value&=(1<<64)-1
        self.write(f'movz {register}, #{value&65535}')
        for shift in (16,32,48):
            word=(value>>shift)&65535
            if word:self.write(f'movk {register}, #{word}, lsl #{shift}')
    def memory(self,opcode,register,base,index):
        offset=index*8
        if offset<=32760:self.write(f'{opcode} {register}, [{base}, #{offset}]')
        else:
            self.integer('x17',offset);self.write(f'{opcode} {register}, [{base}, x17]')
    def load(self,index,register='d0'):self.memory('ldr',register,'x20',index)
    def store(self,index):self.memory('str','d0','x20',index)
    def primitive(self,name):
        if self.hardware_boundaries:
            mode=name in HARDWARE_MATH
            if mode!=self.hardware_mode:
                self.write('msr fpcr, '+('x24' if mode else 'x25'));self.hardware_mode=mode
            if mode:
                for line in HARDWARE_MATH[name]:self.write(line)
                return
        self.serial+=1
        body=self.math[name]
        positions={line[:-1]:i for i,line in enumerate(body) if line.endswith(':')}
        labels={label:str(i+2) for i,label in enumerate(positions)}
        end=str(len(labels)+2)
        for position,line in enumerate(body):
            if line=='ret':self.write('b '+end+'f');continue
            for old,new in labels.items():
                target=new if line.endswith(':') else new+('b' if positions[old]<position else 'f')
                line=re.sub(r'\b'+re.escape(old)+r'\b',target,line)
            self.write(line)
        self.write(end+':')
    @staticmethod
    def leaf(node):
        return isinstance(node,(ast.Name,ast.Constant)) or (
            isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd))
            and isinstance(node.operand,ast.Constant))
    def argument(self,node,register):
        if isinstance(node,ast.Name):
            if node.id in self.inputs:self.memory('ldr',register,'x21',self.inputs[node.id])
            elif node.id in self.locals:self.load(self.locals[node.id],register)
            else:raise ValueError('Unresolved scalar '+node.id)
        else:
            word=struct.unpack('<Q',struct.pack('<d',float(ast.literal_eval(node))))[0]
            self.integer('x16',word);self.write('fmov '+register+', x16')
    def call(self,name,args):
        # Pure scalar leaves need no intermediate store/reload. Nested math
        # retains its original left-to-right evaluation and primitive boundary.
        values=[None if self.leaf(arg) else self.expression(arg) for arg in args]
        for i,(arg,value) in enumerate(zip(args,values)):
            if value is None:self.argument(arg,f'd{i}')
            else:self.load(value,f'd{i}')
        self.primitive(name)
        temporaries=[value for value in values if value is not None]
        result=temporaries[0] if temporaries else self.allocate()
        self.free.extend(temporaries[1:])
        self.store(result);return result
    def rounded(self,node):
        if isinstance(node,ast.BinOp) and type(node.op) in (ast.Add,ast.Sub,ast.Mult,ast.Div):
            name={ast.Add:'metal_add',ast.Sub:'metal_sub',ast.Mult:'metal_mul',ast.Div:'metal_div'}[type(node.op)]
            return self.call(name,[node.left,node.right])
        return self.call('rounded_f32',[node])
    def expression(self,node):
        if isinstance(node,ast.Name):
            value=self.allocate()
            if node.id in self.inputs:self.memory('ldr','d0','x21',self.inputs[node.id])
            elif node.id in self.locals:self.load(self.locals[node.id])
            else:raise ValueError('Unresolved scalar '+node.id)
            self.store(value);return value
        if isinstance(node,ast.Constant) or isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)) and isinstance(node.operand,ast.Constant):
            number=ast.literal_eval(node);value=self.allocate()
            word=struct.unpack('<Q',struct.pack('<d',float(number)))[0]
            self.integer('x16',word);self.write('fmov d0, x16');self.store(value);return value
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub):
            value=self.expression(node.operand);self.load(value);self.write('fneg d0, d0');self.store(value);return value
        if isinstance(node,ast.BinOp) and type(node.op) in (ast.Add,ast.Sub,ast.Mult,ast.Div):
            left=self.expression(node.left);right=self.expression(node.right)
            self.load(left);self.load(right,'d1')
            instruction={ast.Add:'fadd',ast.Sub:'fsub',ast.Mult:'fmul',ast.Div:'fdiv'}[type(node.op)]
            self.write(instruction+' d0, d0, d1');self.store(left);self.free.append(right);return left
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
            name=node.func.id
            if name=='R32' and len(node.args)==1:return self.rounded(node.args[0])
            if name=='RBF16' and len(node.args)==1:
                if not isinstance(node.args[0],ast.BinOp):return self.call('metal_bf16',node.args)
                value=self.rounded(node.args[0])
                self.load(value);self.primitive('metal_bf16');self.store(value);return value
            names={'FMA32':'metal_fma','MetalPackedProduct':'metal_packed_product','RMSRSqrt32':'inverse_root','RMSRoot32':'root','SiluBF16':'silu','SigmoidBF16':'sigmoid','SoftplusBF16':'softplus'}
            if name in names:
                function=names[name]
                if len(node.args)!=SIGNATURES[function]:raise ValueError('Invalid scalar arity')
                return self.call(function,node.args)
            if name=='MetalPackedAccumulate' and len(node.args)==4:
                q=ast.literal_eval(node.args[2]);threshold=packed_overflow_threshold(q)
                return self.call('metal_packed_accumulate',node.args[:3]+[ast.Constant(threshold),node.args[3]])
        raise ValueError('Uncertified ARM scalar syntax '+ast.dump(node))


def write_arm_outputs(path,program,*,joint=False,recycle=True,hardware_boundaries=False,code_blob=False):
    program.validate();path.parent.mkdir(parents=True,exist_ok=True)
    math,math_hash=templates(path.parent)
    names={n for n,_ in program.definitions};edges={n:dependencies(t)&names for n,t in program.definitions}
    groups=[program.outputs] if joint else [(output,) for output in program.outputs]
    counts=[];slots=[];assemblies=[];blobs=[];source=['#![allow(warnings)]\n']
    for index,outputs in enumerate(groups):
        pending=set().union(*(dependencies(o)&names for o in outputs));reachable=set()
        while pending:
            name=pending.pop()
            if name not in reachable:reachable.add(name);pending.update(edges[name]-reachable)
        definitions=[(n,t) for n,t in program.definitions if n in reachable]
        last_use={}
        for position,(_,text) in enumerate(definitions):
            for dependency in dependencies(text)&reachable:last_use[dependency]=position
        for ordinal,output in enumerate(outputs):
            for dependency in dependencies(output)&reachable:last_use[dependency]=len(definitions)+ordinal
        expired={}
        for name,position in last_use.items():expired.setdefault(position,[]).append(name)
        # Set traversal must not determine physical register/storage layout.
        # Canonical releases keep generated machine code reproducible.
        for released in expired.values():released.sort(key=lambda name:int(name[1:]))
        fd,temporary=tempfile.mkstemp(prefix=f'closed-{index}-',suffix='.tmp',dir=path.parent)
        os.close(fd)
        asm_path=Path(temporary)
        with asm_path.open('w') as stream:
            lowering=Lowering(stream,program.inputs,[n for n,_ in definitions],math,f'Lqwm{index}',recycle=recycle,hardware_boundaries=hardware_boundaries)
            def release(position):
                if recycle:
                    for name in expired.get(position,[]):lowering.free.append(lowering.locals.pop(name))
            for position,(name,text) in enumerate(definitions):
                value=lowering.expression(syntax(text))
                if recycle:lowering.locals[name]=value
                else:
                    lowering.load(value);lowering.store(lowering.locals[name]);lowering.free.append(value)
                release(position)
            # Joint output words are stored within this call, after the closure.
            for ordinal,output in enumerate(outputs):
                value=lowering.expression(syntax(output));lowering.load(value)
                if joint:lowering.memory('str','d0','x22',ordinal)
                lowering.free.append(value)
                release(len(definitions)+ordinal)
            lowering.write('msr fpcr, x23')
        h=hashlib.sha256()
        with asm_path.open('rb') as stream:
            while chunk:=stream.read(1024*1024):h.update(chunk)
        final_assembly=path.parent/f'closed-{index}-{h.hexdigest()}.asm'
        os.replace(asm_path,final_assembly);asm_path=final_assembly
        assemblies.append({'file':asm_path.name,'sha256':h.hexdigest(),'bytes':asm_path.stat().st_size})
        if code_blob:
            from qwen_arm_code_blob import assemble
            blob,blob_report=assemble(asm_path);blobs.append(blob_report)
        counts.append(len(definitions));slots.append(lowering.peak)
        name='predict_all_logits' if joint else f'predict_logit{index}'
        result=f'[f64;{len(outputs)}]' if joint else 'f64'
        source.append(f'#[inline(never)]\npub fn {name}(input:&[f64])->{result}{{assert_eq!(input.len(),{len(program.inputs)});\n')
        source.append(f'let mut slots=[std::mem::MaybeUninit::<f64>::uninit();{lowering.peak}];\n')
        if joint:source.append(f'let mut result=[0.0f64;{len(outputs)}];\n')
        else:source.append('let result:f64;\n')
        operands='in("x21") input.as_ptr(),in("x20") slots.as_mut_ptr(),'
        operands+='lateout("x23") _,lateout("x25") _,'
        if hardware_boundaries:operands+='lateout("x24") _,'
        if joint:operands+='in("x22") result.as_mut_ptr(),'
        else:operands+='lateout("d0") result,'
        embedded='include_str!("'+asm_path.name+'")'
        if code_blob:embedded=json.dumps('.incbin "'+str(blob.resolve())+'"')
        source.append('unsafe {std::arch::asm!('+embedded+','+operands+'clobber_abi("C"),options(nostack));}result}\n')
    fd,temporary=tempfile.mkstemp(prefix=path.name,suffix='.tmp',dir=path.parent)
    with os.fdopen(fd,'w') as stream:stream.write(''.join(source))
    os.replace(temporary,path)
    return {'backend':'embedded Apple ARM64 scalar instructions','outputFunctions':len(groups),
        'compileTimeCodeBlobs':blobs,'codeBlobBackend':code_blob,'incorporatedAssembly':assemblies,'assemblyBytes':sum(a['bytes'] for a in assemblies),
        'localProducersPerOutput':counts,'scalarStorageSlots':slots,'mathTemplateSha256':math_hash,
        'directScalarLeafLoads':True,'hardwareF32Boundaries':hardware_boundaries,'callerFpcrRestored':True,'roundingMode':'RN, independent of caller FPCR',
        'scalarSlotsRecycledAfterLastUse':recycle,'inputOnlyFunctions':True,'runtimeGraph':False,'projectionLoops':False,
        'externalMathCalls':False,'wholeModelAdmitted':False,'jointOutputs':joint}

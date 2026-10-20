"""Typed elementary statement IR from Clang C AST, with hygienic call expansion.

No mathematical algorithm is hand substituted. Integer widths, casts, table
selectors, association and early returns come from the source AST. Unsupported
syntax fails closed. This frontend does not certify whole-model logits.
"""
import copy
import json
import re
import struct

TYPES={'float':'f32','double':'f64','double_t':'f64','float_t':'f32',
       'unsigned int':'u32','int':'i32','unsigned long':'u64','long':'i64',
       'unsigned long long':'u64','long long':'i64','unsigned short':'u16',
       'uint16_t':'u16','uint32_t':'u32','uint64_t':'u64','int32_t':'i32','int64_t':'i64'}


def dtype(node):
    t=node['type'];name=t.get('desugaredQualType',t['qualType'])
    name=re.sub(r'\b(const|volatile)\s*','',name).strip()
    if name not in TYPES:raise ValueError('Unsupported elementary type '+name)
    return TYPES[name]


def peel(node):
    while node['kind'] in ('ParenExpr','ImplicitCastExpr') and (node['kind']=='ParenExpr' or node.get('castKind') in ('LValueToRValue','FunctionToPointerDecay','ArrayToPointerDecay','BuiltinFnToFnPtr','NoOp')):
        node=node['inner'][0]
    return node


class Lowerer:
    def __init__(self,program):
        self.source=program;self.serial=0;self.active=[]
        self.table_names={};self.tables={}

    def fresh(self,name):
        self.serial+=1;return 'm'+str(self.serial)+'_'+name

    def expr(self,node,env):
        node=peel(node);kind=node['kind'];args=node.get('inner',[])
        if kind in ('IntegerLiteral','FloatingLiteral'):
            t=dtype(node)
            if t.startswith('f'):
                fmt='f' if t=='f32' else 'd';bits=struct.pack('<'+fmt,float(node['value'])).hex()
                return {'op':'constant','dtype':t,'bits':bits}
            return {'op':'constant','dtype':t,'value':int(node['value'])}
        if kind=='DeclRefExpr':
            name=node['referencedDecl']['name']
            if name not in env:raise ValueError('Unbound elementary scalar '+name)
            return {'op':'scalar','dtype':dtype(node),'name':env[name]}
        if kind in ('CStyleCastExpr','ImplicitCastExpr'):
            return {'op':'cast','dtype':dtype(node),'arg':self.expr(args[0],env)}
        if kind=='UnaryOperator':
            return {'op':'unary','dtype':dtype(node),'operator':node['opcode'],'arg':self.expr(args[0],env)}
        if kind=='BinaryOperator':
            return {'op':'binary','dtype':dtype(node),'operator':node['opcode'],'args':[self.expr(x,env) for x in args]}
        if kind=='ConditionalOperator':
            return {'op':'select','dtype':dtype(node),'condition':self.expr(args[0],env),
                    'yes':self.expr(args[1],env),'no':self.expr(args[2],env)}
        if kind=='CallExpr':
            callee=peel(args[0]);name=callee['referencedDecl']['name']
            values=[self.expr(x,env) for x in args[1:]]
            if name=='__builtin_expect':return values[0]
            if name=='__builtin_inff':return {'op':'constant','dtype':'f32','bits':'0000807f'}
            return self.function(name,values)
        if kind=='MemberExpr':
            base=peel(args[0])
            # C's asuint/asfloat macros are one-member union reinterpretations.
            if base['kind']=='CompoundLiteralExpr':
                init=base['inner'][0];value=self.expr(init['inner'][0],env)
                if value['dtype'] not in ('f32','f64','u32','u64') or dtype(node) not in ('f32','f64','u32','u64'):
                    raise ValueError('Unsupported union reinterpretation')
                return {'op':'bits','dtype':dtype(node),'arg':value}
            return self.table(node,env)
        if kind=='ArraySubscriptExpr':return self.table(node,env)
        raise ValueError('Unsupported elementary expression '+kind)

    def table(self,node,env):
        path=[];base=node
        while True:
            base=peel(base)
            if base['kind']=='MemberExpr':path.append(('field',base['name']));base=base['inner'][0]
            elif base['kind']=='ArraySubscriptExpr':
                path.append(('index',base['inner'][1]));base=base['inner'][0]
            else:break
        if base['kind']!='DeclRefExpr':raise ValueError('Nonconstant mathematical table')
        name=base['referencedDecl']['name'];table=self.source['tables'][name]
        init=table['inner'][0];record_name=table['type']['qualType'].replace('const ','').replace('struct ','')
        index=None;selected=[]
        for kind,item in reversed(path):
            if kind=='field':
                # Initializer order is Clang's semantic field order, not source
                # designator order. Anonymous records are selected structurally.
                records=self.source['records']
                fields=records.get(record_name)
                if fields is None:
                    candidates=list({json.dumps(v,sort_keys=True):json.dumps(v,sort_keys=True) for v in records.values() if any(f['name']==item for f in v)})
                    candidates=[json.loads(v) for v in candidates]
                    if len(candidates)!=1:raise ValueError('Ambiguous mathematical record '+item)
                    fields=candidates[0]
                offset=next(i for i,f in enumerate(fields) if f['name']==item)
                if index is None:init=init['inner'][offset]
                else:init=copy.deepcopy(init);init['inner']=[v['inner'][offset] for v in init['inner']]
                record_name=fields[offset]['type']['qualType'].replace('const ','').replace('struct ','')
                selected.append(item)
            else:
                if index is not None:raise ValueError('Multidimensional math table unsupported')
                index=self.expr(item,env)
        if index is None:return self.expr(init,{})
        key=name+'_'+'_'.join(selected)
        values=[self.expr(v,{}) for v in init['inner']]
        if key in self.tables and self.tables[key]!=values:raise ValueError('Table identity conflict')
        self.tables[key]=values
        return {'op':'table','dtype':dtype(node),'name':key,'index':index}

    def statements(self,node,env):
        kind=node['kind'];args=node.get('inner',[])
        if kind=='CompoundStmt':
            result=[]
            for child in args:result.extend(self.statements(child,env))
            return result
        if kind=='DeclStmt':
            result=[]
            for var in args:
                name=self.fresh(var['name']);env[var['name']]=name
                statement={'op':'declare','name':name,'dtype':dtype(var)}
                if var.get('inner'):statement['value']=self.expr(var['inner'][0],env)
                result.append(statement)
            return result
        if kind=='ReturnStmt':return [{'op':'return','value':self.expr(args[0],env)}]
        if kind=='IfStmt':
            return [{'op':'if','condition':self.expr(args[0],env),
                     'yes':self.statements(args[1],dict(env)),
                     'no':self.statements(args[2],dict(env)) if len(args)>2 else []}]
        if kind in ('BinaryOperator','CompoundAssignOperator'):
            left=peel(args[0]);name=env[left['referencedDecl']['name']]
            value=self.expr(args[1],env)
            if kind=='CompoundAssignOperator':
                t=node.get('computeResultType',node['type']);compute=dtype({'type':t})
                lhs={'op':'cast','dtype':compute,'arg':self.expr(left,env)}
                value={'op':'binary','dtype':compute,'operator':node['opcode'][:-1],
                       'args':[lhs,{'op':'cast','dtype':compute,'arg':value}]}
                value={'op':'cast','dtype':dtype(left),'arg':value}
            elif node['opcode']!='=':raise ValueError('Unsupported expression statement')
            return [{'op':'assign','name':name,'value':value}]
        raise ValueError('Unsupported elementary statement '+kind)

    def function(self,name,values):
        if name in self.active:raise ValueError('Recursive mathematical function')
        function=self.source['functions'].get(name)
        if function is None:raise ValueError('Unresolved mathematical function '+name)
        parameters=[n for n in function['inner'] if n['kind']=='ParmVarDecl']
        if len(parameters)!=len(values):raise ValueError('Mathematical function arity')
        env={};bindings=[]
        for parameter,value in zip(parameters,values):
            variable=self.fresh(parameter['name']);env[parameter['name']]=variable
            bindings.append({'op':'declare','name':variable,'dtype':dtype(parameter),'value':value})
        self.active.append(name)
        try:body=self.statements(next(n for n in function['inner'] if n['kind']=='CompoundStmt'),env)
        finally:self.active.pop()
        result=TYPES[function['type']['qualType'].split(' (')[0]]
        return {'op':'block','dtype':result,'statements':bindings+body}

    def lower(self):
        roots={}
        for name in self.source['roots']:
            f=self.source['functions'][name]
            p=[n for n in f['inner'] if n['kind']=='ParmVarDecl']
            roots[name]=self.function(name,[{'op':'scalar','dtype':dtype(n),'name':'input'+str(i)} for i,n in enumerate(p)])
        return {'schema':'elementary-open-math-v1','roots':roots,'tables':self.tables,
                'sourceHashes':self.source['sourceHashes'],'loweredToElementaryIR':True,
                'wholeModelParity':False}


def rust_expression(node):
    op=node['op'];t=node['dtype']
    if op=='constant':
        return f'{t}::from_bits(0x{bytes.fromhex(node["bits"])[::-1].hex()})' if t.startswith('f') else f'{node["value"]}{t}'
    if op=='scalar':return node['name']
    if op=='cast':return '('+rust_expression(node['arg'])+' as '+t+')'
    if op=='bits':
        value=rust_expression(node['arg']);source=node['arg']['dtype']
        if t==source:return value
        if t.startswith('f') and source.startswith('u'):return t+'::from_bits('+value+')'
        if source.startswith('f') and t.startswith('u'):return '('+value+').to_bits()'
        raise ValueError('Invalid reinterpretation')
    if op=='unary':
        a=rust_expression(node['arg']);operator=node['operator']
        if operator=='!':return '(if '+truth(node['arg'])+' {0'+t+'} else {1'+t+'})'
        if operator=='~':return '(!'+a+')'
        if operator=='-' and t.startswith(('i','u')):return '('+a+').wrapping_neg()'
        if operator in ('+','-'):return '('+('' if operator=='+' else '-')+a+')'
        raise ValueError('Unsupported unary operator')
    if op=='binary':
        a,b=[rust_expression(x) for x in node['args']];operator=node['operator']
        if operator in ('<','>','<=','>=','==','!='):return '('+a+operator+b+') as '+t
        if operator in ('&&','||'):return '('+truth(node['args'][0])+operator+truth(node['args'][1])+') as '+t
        if t.startswith(('u','i')) and operator in ('+','-','*','<<','>>'):
            method={'+':'add','-':'sub','*':'mul','<<':'shl','>>':'shr'}[operator]
            if operator in ('<<','>>'):b='('+b+') as u32'
            return '('+a+').wrapping_'+method+'('+b+')'
        if operator not in ('+','-','*','/','%','&','|','^'):raise ValueError('Unsupported binary operator '+operator)
        return '('+a+operator+b+')'
    if op=='select':return '(if '+truth(node['condition'])+' {'+rust_expression(node['yes'])+'} else {'+rust_expression(node['no'])+'})'
    if op=='table':return node['name']+'[('+rust_expression(node['index'])+') as usize]'
    if op=='block':return '((|| -> '+t+' {\n'+rust_statements(node['statements'])+'\n})())'
    raise ValueError('Unresolved elementary operation '+op)


def truth(node):return '('+rust_expression(node)+' != 0'+node['dtype']+')'


def rust_statements(statements):
    lines=[]
    for s in statements:
        op=s['op']
        if op=='declare':lines.append('let mut '+s['name']+':'+s['dtype']+('='+rust_expression(s['value']) if 'value' in s else '')+';')
        elif op=='assign':lines.append(s['name']+'='+rust_expression(s['value'])+';')
        elif op=='return':lines.append('return '+rust_expression(s['value'])+';')
        elif op=='if':lines.append('if '+truth(s['condition'])+' {\n'+rust_statements(s['yes'])+'\n} else {\n'+rust_statements(s['no'])+'\n}')
        else:raise ValueError('Unresolved elementary statement '+op)
    return '\n'.join(lines)


def emit(program):
    lines=['#![allow(unused_mut,unused_parens,non_upper_case_globals)]']
    for name,values in program['tables'].items():
        t=values[0]['dtype'];lines.append('const '+name+':['+t+';'+str(len(values))+']=['+','.join(rust_expression(v) for v in values)+'];')
    for name,root in program['roots'].items():lines.append('pub fn open_'+name+'(input0:f32)->f32 {'+rust_expression(root)+'}')
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('program');p.add_argument('output');a=p.parse_args()
    lowered=Lowerer(json.loads(Path(a.program).read_text())).lower()
    Path(a.output+'.json').write_text(json.dumps(lowered,separators=(',',':'))+'\n')
    Path(a.output+'.rs').write_text(emit(lowered))

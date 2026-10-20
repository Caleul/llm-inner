"""Partially evaluate checkpoint Jinja into Rust for the text input interface.

All roles/options are fixed at build time; only the user's text is symbolic.
Unsupported reachable syntax fails compilation. No template interpreter or
source template is required by the generated inference function.
"""
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import jinja2
from jinja2 import nodes


@dataclass(frozen=True)
class Expression:
    kind:str
    args:tuple=()
    dtype:str='str'


class Undefined:
    pass
UNDEFINED=Undefined()


def is_undefined(value):return isinstance(value,Undefined)
def truth(value):
    if is_undefined(value):return False
    if isinstance(value,Expression):
        return value if value.dtype=='bool' else Expression('nonempty',(value,),'bool')
    return bool(value)
def negate(value):
    value=truth(value)
    return not value if isinstance(value,bool) else value.args[0] if value.kind=='not' else Expression('not',(value,),'bool')
def conjunction(a,b):
    a,b=truth(a),truth(b)
    if a is False or b is False:return False
    if a is True:return b
    if b is True:return a
    return a if a==b else Expression('and',(a,b),'bool')
def choose(condition,a,b):
    condition=truth(condition)
    if isinstance(condition,bool):return a if condition else b
    if a==b:return a
    if a is True and b is False:return condition
    if a is False and b is True:return negate(condition)
    dtype=a.dtype if isinstance(a,Expression) else 'bool' if isinstance(a,bool) else 'str'
    return Expression('choose',(condition,a,b),dtype)
def concat(values):
    parts=[]
    for value in values:
        if is_undefined(value):value=''
        if isinstance(value,Expression) and value.kind=='concat':items=value.args
        else:items=(value,)
        for item in items:
            if not isinstance(item,(str,Expression)):item=str(item)
            if item=='':continue
            if parts and isinstance(parts[-1],str) and isinstance(item,str):parts[-1]+=item
            else:parts.append(item)
    return '' if not parts else parts[0] if len(parts)==1 else Expression('concat',tuple(parts))


class TemplateCompiler:
    def __init__(self):self.macros={};self.errors=[];self.guard=True;self.evaluated=0;self.dynamic_conditions=0
    def evaluate(self,node,env):
        self.evaluated+=1
        if isinstance(node,(nodes.Const,nodes.TemplateData)):return node.value if isinstance(node,nodes.Const) else node.data
        if isinstance(node,nodes.Name):return env.get(node.name,UNDEFINED)
        if isinstance(node,(nodes.Tuple,nodes.List)):return [self.evaluate(item,env) for item in node.items]
        if isinstance(node,nodes.Getattr):
            value=self.evaluate(node.node,env)
            if isinstance(value,dict):return value.get(node.attr,UNDEFINED)
            if isinstance(value,(str,Expression)) and node.attr in ('startswith','endswith'):return (node.attr,value)
            return UNDEFINED
        if isinstance(node,nodes.Getitem):return self.evaluate(node.node,env)[self.evaluate(node.arg,env)]
        if isinstance(node,nodes.Slice):
            return slice(*(self.evaluate(item,env) if item is not None else None for item in (node.start,node.stop,node.step)))
        if isinstance(node,(nodes.Add,nodes.Sub)):
            a,b=self.evaluate(node.left,env),self.evaluate(node.right,env)
            if isinstance(node,nodes.Add) and (isinstance(a,(str,Expression)) or isinstance(b,(str,Expression))):return concat((a,b))
            return a+b if isinstance(node,nodes.Add) else a-b
        if isinstance(node,nodes.Concat):return concat(self.evaluate(item,env) for item in node.nodes)
        if isinstance(node,nodes.Neg):return -self.evaluate(node.node,env)
        if isinstance(node,nodes.Not):return negate(self.evaluate(node.node,env))
        if isinstance(node,(nodes.And,nodes.Or)):
            left=truth(self.evaluate(node.left,env))
            if isinstance(node,nodes.And):
                return False if left is False else conjunction(left,self.evaluate(node.right,env))
            return True if left is True else negate(conjunction(negate(left),negate(self.evaluate(node.right,env))))
        if isinstance(node,nodes.Compare):
            value=self.evaluate(node.expr,env);answer=True
            for operand in node.ops:
                other=self.evaluate(operand.expr,env)
                if isinstance(value,Expression) or isinstance(other,Expression):
                    if operand.op not in ('eq','ne','gt','gteq','lt','lteq'):raise ValueError('Unsupported symbolic comparison')
                    result=Expression(operand.op,(value,other),'bool')
                else:
                    functions={'eq':lambda:a==b,'ne':lambda:a!=b,'in':lambda:a in b,'notin':lambda:a not in b,
                               'gt':lambda:a>b,'gteq':lambda:a>=b,'lt':lambda:a<b,'lteq':lambda:a<=b}
                    a,b=value,other;result=functions[operand.op]()
                answer=conjunction(answer,result);value=other
            return answer
        if isinstance(node,nodes.Test):
            value=self.evaluate(node.node,env)
            if node.name=='undefined':return is_undefined(value)
            if node.name=='defined':return not is_undefined(value)
            if node.name=='string':return isinstance(value,str) or isinstance(value,Expression) and value.dtype=='str'
            if node.name=='mapping':return isinstance(value,dict)
            if node.name=='iterable':return isinstance(value,(str,list,tuple,dict))
            if node.name=='none':return value is None
            if node.name=='true':return value is True
            if node.name=='false':return value is False
            raise ValueError('Unsupported reachable Jinja test '+node.name)
        if isinstance(node,nodes.Filter):
            value=self.evaluate(node.node,env)
            if node.name=='trim':return Expression('trim',(value,)) if isinstance(value,Expression) else str(value).strip()
            if node.name=='length':return len(value)
            if node.name=='default':return self.evaluate(node.args[0],env) if is_undefined(value) else value
            raise ValueError('Unsupported reachable Jinja filter '+node.name)
        if isinstance(node,nodes.CondExpr):
            condition=truth(self.evaluate(node.test,env))
            if isinstance(condition,bool):return self.evaluate(node.expr1 if condition else node.expr2,env)
            guard=self.guard
            self.guard=conjunction(guard,condition);yes=self.evaluate(node.expr1,env)
            self.guard=conjunction(guard,negate(condition));no=self.evaluate(node.expr2,env);self.guard=guard
            return choose(condition,yes,no)
        if isinstance(node,nodes.Call):
            if isinstance(node.node,nodes.Name):
                name=node.node.name
                if name=='namespace':return {item.key:self.evaluate(item.value,env) for item in node.kwargs}
                if name=='raise_exception':
                    self.errors.append((self.guard,self.evaluate(node.args[0],env)));return ''
                if name in self.macros:
                    macro=self.macros[name];child=env.copy()
                    defaults=[self.evaluate(item,env) for item in macro.defaults]
                    values=[self.evaluate(item,env) for item in node.args]
                    kwargs={item.key:self.evaluate(item.value,env) for item in node.kwargs}
                    first_default=len(macro.args)-len(defaults)
                    for index,arg in enumerate(macro.args):
                        child[arg.name]=values[index] if index<len(values) else kwargs.get(arg.name,defaults[index-first_default] if index>=first_default else UNDEFINED)
                    return self.statements(macro.body,child)
            function=self.evaluate(node.node,env)
            if isinstance(function,tuple) and function[0] in ('startswith','endswith'):
                method,value=function;argument=self.evaluate(node.args[0],env)
                return Expression(method,(value,argument),'bool') if isinstance(value,Expression) else getattr(value,method)(argument)
            raise ValueError('Unsupported reachable template call')
        raise ValueError('Unsupported reachable Jinja expression '+type(node).__name__)

    def assign(self,target,value,env):
        if isinstance(target,nodes.Name):env[target.name]=value
        elif isinstance(target,nodes.NSRef):env[target.name][target.attr]=value
        else:raise ValueError('Unsupported reachable template assignment')

    def conditional(self,node,env):
        condition=truth(self.evaluate(node.test,env))
        otherwise=node.else_ if not node.elif_ else [node.elif_[0]]
        if node.elif_:
            remaining=copy.copy(node.elif_[0]);remaining.elif_=node.elif_[1:];remaining.else_=node.else_;otherwise=[remaining]
        if isinstance(condition,bool):return self.statements(node.body if condition else otherwise,env)
        self.dynamic_conditions+=1
        yes=copy.deepcopy(env);no=copy.deepcopy(env);guard=self.guard
        self.guard=conjunction(guard,condition);a=self.statements(node.body,yes)
        self.guard=conjunction(guard,negate(condition));b=self.statements(otherwise,no);self.guard=guard
        def merge(original,left,right):
            for name in set(left)|set(right):
                l,r=left.get(name,UNDEFINED),right.get(name,UNDEFINED)
                if isinstance(l,dict) and isinstance(r,dict):
                    existing=original.setdefault(name,{});merge(existing,l,r)
                elif is_undefined(l) and is_undefined(r):original[name]=UNDEFINED
                else:original[name]=choose(condition,l,r)
        merge(env,yes,no)
        return choose(condition,a,b)

    def statements(self,body,env):
        output=[]
        for node in body:
            if isinstance(node,nodes.Assign):self.assign(node.target,self.evaluate(node.node,env),env)
            elif isinstance(node,nodes.Macro):self.macros[node.name]=node
            elif isinstance(node,nodes.Output):output.extend(self.evaluate(item,env) for item in node.nodes)
            elif isinstance(node,nodes.If):output.append(self.conditional(node,env))
            elif isinstance(node,nodes.For):
                items=self.evaluate(node.iter,env)
                if isinstance(items,Expression):raise ValueError('Template iteration must be fixed before compilation')
                if not items:output.append(self.statements(node.else_,env))
                for index,item in enumerate(items):
                    child=env.copy();self.assign(node.target,item,child)
                    child['loop']={'index0':index,'index':index+1,'first':index==0,'last':index==len(items)-1,
                                   'previtem':items[index-1] if index else UNDEFINED,'nextitem':items[index+1] if index+1<len(items) else UNDEFINED}
                    output.append(self.statements(node.body,child))
            else:raise ValueError('Unsupported reachable Jinja statement '+type(node).__name__)
        return concat(output)

    def compile(self,template,*,thinking):
        tree=jinja2.Environment(autoescape=False).parse(template)
        env={'messages':[{'role':'user','content':Expression('input')}],
             'enable_thinking':thinking,'add_generation_prompt':True,'tools':[], 'add_vision_id':False}
        expression=self.statements(tree.body,env)
        self.resolved_options={'reasoningEffort':env.get('resolved_reasoning_effort',None),
                               'enableThinking':thinking,'addGenerationPrompt':True,
                               'tools':False,'addVisionId':False}
        return expression,self.errors


def rust_string(value):
    result='"'
    replacements={'"':'\\"','\\':'\\\\','\n':'\\n','\r':'\\r','\t':'\\t'}
    for char in value:result+=replacements.get(char,f'\\u{{{ord(char):x}}}' if ord(char)<32 or ord(char)==127 else char)
    return result+'"'


def rust_expression(value):
    if isinstance(value,str):return rust_string(value)+'.to_owned()'
    if isinstance(value,bool):return 'true' if value else 'false'
    if isinstance(value,int):return str(value)
    if is_undefined(value):raise ValueError('Undefined runtime template dependency')
    kind,args=value.kind,value.args
    if kind=='input':return 'input.to_owned()'
    if kind=='trim':return f'({rust_expression(args[0])}).trim_matches(python_whitespace).to_owned()'
    if kind=='concat':return 'vec!['+','.join(rust_expression(item) for item in args)+'].concat()'
    if kind=='choose':return f'(if {rust_expression(args[0])} {{{rust_expression(args[1])}}} else {{{rust_expression(args[2])}}})'
    if kind in ('startswith','endswith'):return f'({rust_expression(args[0])}).'+('starts_with' if kind=='startswith' else 'ends_with')+'(&'+rust_expression(args[1])+')'
    if kind=='not':return f'(!{rust_expression(args[0])})'
    if kind=='and':return '('+'&&'.join(rust_expression(item) for item in args)+')'
    if kind=='nonempty':return f'(!({rust_expression(args[0])}).is_empty())'
    if kind in ('eq','ne','gt','gteq','lt','lteq'):
        op={'eq':'==','ne':'!=','gt':'>','gteq':'>=','lt':'<','lteq':'<='}[kind]
        return f'({rust_expression(args[0])}{op}{rust_expression(args[1])})'
    raise ValueError('Unresolved template expression '+kind)


def compile_rust(template,*,thinking):
    compiler=TemplateCompiler();expression,errors=compiler.compile(template,thinking=thinking)
    whitespace=[i for i in range(0x110000) if chr(i).isspace()]
    patterns='|'.join("'\\u{"+f'{value:x}'+'}\'' for value in whitespace)
    source='fn python_whitespace(c:char)->bool{matches!(c,'+patterns+')}\n'
    source+='pub fn render_prompt(input:&str)->Result<String,String>{\n'
    for condition,message in errors:
        if condition is not False:source+='if '+rust_expression(condition)+'{return Err('+rust_expression(message)+');}\n'
    source+='Ok('+rust_expression(expression)+')}\n'
    report={'templateSha256':hashlib.sha256(template.encode()).hexdigest(),'enableThinking':thinking,
            'reasoningEffort':compiler.resolved_options['reasoningEffort'],'addGenerationPrompt':True,
            'fixedTemplateOptions':compiler.resolved_options,
            'inputSchema':'one user message containing arbitrary UTF-8 text','evaluatedSyntaxNodes':compiler.evaluated,
            'survivingInputConditions':compiler.dynamic_conditions,'runtimeTemplateInterpreter':False,
            'wholeModelParity':False,'textFlowParity':False}
    return source,report

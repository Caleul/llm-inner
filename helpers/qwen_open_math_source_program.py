"""Import pinned open math bodies and tables as compiler inputs, before passes.

This is a source frontend, not a linked math library or an admitted final IR.
The numerical compiler must lower every imported statement, conversion,
table access and decision. Raw C calls are never certified by this importer.
"""
import argparse,hashlib,json,subprocess
from pathlib import Path

SOURCES=('expf.c','exp2f_data.c','sqrtf.c','sqrt_data.c','logf.c','logf_data.c',
         '__math_oflowf.c','__math_uflowf.c','__math_xflowf.c',
         '__math_invalidf.c','__math_divzerof.c')

def normalize(node):
    if isinstance(node,list):return [normalize(value) for value in node]
    if not isinstance(node,dict):return node
    return {key:normalize(value) for key,value in node.items()
            if key not in ('id','loc','range','previousDecl','parentDeclContextId','isReferenced','isUsed','referencedMemberDecl','typeAliasDeclId')}

def walk(node):
    yield node
    for child in node.get('inner',[]):yield from walk(child)

def import_program(source,output,clang='clang'):
    source=Path(source).resolve();output=Path(output);output.mkdir(parents=True,exist_ok=True)
    functions={};tables={};records={};hashes={};commands=[]
    flags=['-target','x86_64-linux-gnu','-nostdinc','-std=c99','-ffp-contract=off','-fno-fast-math','-Wno-shift-op-parentheses']
    for directory in ('arch/x86_64','arch/generic','src/include','src/internal','obj/include','include','src/math'):
        flags+=['-I',str(source/directory)]
    for name in SOURCES:
        path=source/'src/math'/name;hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        command=[clang,*flags,'-Xclang','-ast-dump=json','-fsyntax-only',str(path)];commands.append(command)
        result=subprocess.run(command,check=True,capture_output=True)
        ast=json.loads(result.stdout)
        for record in walk(ast):
            if record['kind']=='RecordDecl' and record.get('completeDefinition'):
                fields=[child for child in record.get('inner',[]) if child['kind']=='FieldDecl']
                records[record.get('name',record.get('id'))]=normalize(fields)
        for node in ast['inner']:
            name=node.get('name')
            if node['kind']=='FunctionDecl' and any(child['kind']=='CompoundStmt' for child in node.get('inner',[])):
                item=normalize(node)
                if name in functions and functions[name]!=item:raise ValueError('Conflicting mathematical definitions: '+name)
                functions[name]=item
            elif node['kind']=='VarDecl' and 'init' in node:
                item=normalize(node)
                if name in tables and tables[name]!=item:raise ValueError('Conflicting mathematical tables: '+name)
                tables[name]=item
    roots=('expf','sqrtf','logf');selected={};unresolved=set();pending=list(roots)
    while pending:
        name=pending.pop()
        if name in selected:continue
        if name not in functions:unresolved.add(name);continue
        node=functions[name];selected[name]=node
        for child in walk(node):
            reference=child.get('referencedDecl',{})
            if reference.get('kind')=='FunctionDecl':pending.append(reference['name'])
    program={'schema':'pinned-open-math-source-program-v1','roots':list(roots),
             'functions':selected,'tables':tables,'records':records,'unresolvedFunctionSymbols':sorted(unresolved),
             'sourceHashes':hashes,'clangVersion':subprocess.check_output([clang,'--version'],text=True),
             'commands':commands,'numericTarget':'x86_64 Linux, no contraction or fast math',
             'loweredToElementaryIR':False,'wholeModelParity':False,
             'stage':'Compiler source input; lowering and substitution passes still required'}
    (output/'open-math-program.json').write_text(json.dumps(program,separators=(',',':'))+'\n')
    return program

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('source');parser.add_argument('output');args=parser.parse_args()
    p=import_program(args.source,args.output)
    print(json.dumps({'functions':len(p['functions']),'tables':len(p['tables']),
                      'unresolved':p['unresolvedFunctionSymbols'],'loweredToElementaryIR':False}))

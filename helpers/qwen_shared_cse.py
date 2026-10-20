"""Incremental, exact structural sharing of completely defined scalar producers.

No reassociation, distribution or erasure of rounding boundaries. Every alias
is substituted and canonicalized in the current node before processing the
next producer. The compile-time DAG never appears in the runtime artifact.
"""
import ast
from direct_sympy_scalar import ScalarProgram
from direct_sympy_strings import syntax
from qwen_scalar_prune import prune

PURE_OPERATORS={'Max32','FastExp2_32','MMA8BF16','MMA8F32BF16','Dot4F32','MMA8F32','R32','RBF16','FMA32','RMSRSqrt32','RMSRoot32','Exp32','FastExp32','Piecewise',
                'MetalPackedProduct','MetalPackedAccumulate','SiluBF16','SigmoidBF16','SoftplusBF16'}


def share(program):
    program.validate();bindings={name:name for name in program.inputs};common={};definitions=[];aliases=0;duplicates=0
    class Bind(ast.NodeTransformer):
        def visit_Name(self,node):
            if node.id.startswith('X'):
                if node.id not in bindings:raise ValueError('Unresolved producer: '+node.id)
                return ast.copy_location(ast.Name(id=bindings[node.id],ctx=ast.Load()),node)
            return node
    def bind(text):
        node=Bind().visit(syntax(text))
        for child in ast.walk(node):
            if isinstance(child,ast.Call) and (not isinstance(child.func,ast.Name) or child.func.id not in PURE_OPERATORS):raise ValueError('Uncertified or impure scalar call')
        return node
    for name,text in program.definitions:
        node=bind(text)
        if isinstance(node,ast.Name):bindings[name]=node.id;aliases+=1;continue
        key=ast.dump(node,include_attributes=False)
        if key in common:bindings[name]=common[key];duplicates+=1;continue
        common[key]=name;bindings[name]=name;definitions.append((name,ast.unparse(node)))
    outputs=tuple(ast.unparse(bind(text)) for text in program.outputs)
    result=prune(ScalarProgram(program.inputs,tuple(definitions),outputs).validate())
    return result,{'originalProducers':len(program.definitions),'sharedProducers':len(result.definitions),
      'aliasesResolved':aliases,'identicalProducerCalculationsEliminated':duplicates,
      'reassociation':False,'roundingBoundariesPreserved':True,'inputsUnchanged':result.inputs==program.inputs,
      'outputCountUnchanged':len(result.outputs)==len(program.outputs),'finalArtifactAdmitted':False}

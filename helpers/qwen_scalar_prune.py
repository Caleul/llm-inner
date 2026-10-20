"""Remove unreachable compile-time producers while preserving original input ABI/order."""
from direct_sympy_scalar import ScalarProgram,dependencies


def prune(program):
    program.validate()
    expressions=dict(program.definitions)
    pending=set().union(*(dependencies(output) for output in program.outputs))&expressions.keys()
    reachable=set()
    while pending:
        name=pending.pop()
        if name in reachable:continue
        reachable.add(name)
        pending.update((dependencies(expressions[name])&expressions.keys())-reachable)
    return ScalarProgram(program.inputs,tuple((name,text) for name,text in program.definitions if name in reachable),program.outputs).validate()

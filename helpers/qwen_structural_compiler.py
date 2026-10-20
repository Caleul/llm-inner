"""Typed compile-time expressions with certified CAS bridges.

JSON is authoritative. Strings exist only during a certified CAS pass. This
module is not a Qwen architecture adapter or an admitted inference artifact.
Numeric boundaries remain explicit until separately certified lowering.
"""
import ast
import copy
import hashlib
import json
import math
import re
import struct

from direct_sympy_strings import StringCompiler, syntax
from qwen_structural_inputs import ScalarInputs, decode


NUMERIC = {'Max32', 'FastExp2_32', 'MMA8BF16', 'MMA8F32BF16', 'Dot4F32', 'MMA8F32', 'R16', 'R32', 'RBF16', 'FMA32', 'sqrt', 'Exp32', 'FastExp32', 'Silu16',
           'RMSRSqrt32', 'RMSRoot32', 'MetalPackedProduct',
           'MetalPackedAccumulate', 'SiluBF16', 'SigmoidBF16', 'SoftplusBF16'}
BIN = {'add': ast.Add, 'sub': ast.Sub, 'mul': ast.Mult, 'div': ast.Div}
CMP = {'lt': ast.Lt, 'le': ast.LtE, 'gt': ast.Gt, 'ge': ast.GtE,
       'eq': ast.Eq, 'ne': ast.NotEq}
WORD = {name: ('u64', ('u64', 'u64')) for name in (
    'U64Add', 'U64Sub', 'U64Mul', 'U64Div', 'U64And', 'U64Or', 'U64Xor', 'U64Shr', 'U64Shl')}
WORD.update({'Bits64': ('u64', ('f64',)), 'U64FromF64': ('u64', ('f64',)),
             'Float64': ('f64', ('u64',)), 'F64FromU64': ('f64', ('u64',))})


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def literal(value):
    if type(value) is bool:
        return {'kind': 'literal', 'dtype': 'bool', 'value': value}
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('Nonfinite literals need explicit bitwise lowering')
    return {'kind': 'literal', 'dtype': 'f64',
            'bits': struct.pack('>d', number).hex()}


def literal_value(node):
    if node['dtype'] == 'bool':
        if type(node['value']) is not bool: raise ValueError('Invalid boolean')
        return node['value']
    if node['dtype'] == 'u64':
        value = node['value']
        if type(value) is not int or not 0 <= value < 2**64: raise ValueError('Invalid unsigned word')
        return value
    bits = node['bits']
    if not isinstance(bits, str) or not re.fullmatch('[0-9a-f]{16}', bits):
        raise ValueError('Exact f64 bits required')
    number = struct.unpack('>d', bytes.fromhex(bits))[0]
    if not math.isfinite(number): raise ValueError('Nonfinite CAS literal')
    return number


def bridge(node):
    """Validate types and construct an ordered AST without symbolic evaluation."""
    kind, dtype = node['kind'], node['dtype']
    if dtype not in ('f64', 'bool', 'u64'): raise ValueError('Unsupported CAS type')
    if kind == 'literal': return ast.Constant(literal_value(node))
    if kind in ('input', 'local'):
        if not re.fullmatch(r'X[1-9][0-9]*', node['name']):
            raise ValueError('Invalid typed scalar binding')
        return ast.Name(id=node['name'], ctx=ast.Load())
    if kind in ('binary', 'compare'):
        left, right = node['args']
        if left['dtype'] != right['dtype'] or left['dtype'] not in ('f64', 'u64'):
            raise ValueError('Explicit numeric operands required')
        if kind == 'binary':
            if dtype != 'f64' or left['dtype'] != 'f64': raise ValueError('Invalid arithmetic result')
            return ast.BinOp(bridge(left), BIN[node['operator']](), bridge(right))
        if dtype != 'bool': raise ValueError('Invalid comparison result')
        return ast.Compare(bridge(left), [CMP[node['operator']]()], [bridge(right)])
    if kind == 'neg':
        if dtype != 'f64' or node['arg']['dtype'] != dtype: raise ValueError('Invalid negation')
        return ast.UnaryOp(ast.USub(), bridge(node['arg']))
    if kind == 'word':
        name = node['operator']
        result, arguments = WORD[name]
        if dtype != result or tuple(arg['dtype'] for arg in node['args']) != arguments:
            raise ValueError('Invalid word signature')
        return ast.Call(ast.Name(name, ast.Load()), [bridge(x) for x in node['args']], [])
    if kind == 'logical':
        if dtype!='bool' or any(arg['dtype']!='bool' for arg in node['args']):raise ValueError('Boolean operands required')
        operator=node['operator']
        if operator=='not' and len(node['args'])==1:return ast.UnaryOp(ast.Not(),bridge(node['args'][0]))
        if operator not in ('and','or') or not node['args']:raise ValueError('Invalid logical operation')
        return ast.BoolOp(ast.And() if operator=='and' else ast.Or(),[bridge(x) for x in node['args']])
    if kind == 'numeric':
        name = node['operator']
        if name not in NUMERIC or dtype != 'f64': raise ValueError('Unregistered numeric boundary')
        expected = 2 if name == 'Max32' else 8 if name == 'Dot4F32' else 19 if name in ('MMA8F32','MMA8BF16','MMA8F32BF16') else 4 if name == 'MetalPackedAccumulate' else 3 if name in ('FMA32', 'MetalPackedProduct') else 1
        if len(node['args']) != expected or any(x['dtype'] != 'f64' for x in node['args']):
            raise ValueError('Invalid numerical boundary signature')
        if name in ('MMA8F32','MMA8BF16','MMA8F32BF16') and any(arg['kind'] != 'literal' or literal_value(arg) not in range(8) for arg in node['args'][-2:]):
            raise ValueError('Fixed native matrix fragment coordinates required')
        return ast.Call(ast.Name(name, ast.Load()), [bridge(x) for x in node['args']], [])
    if kind == 'branch':
        arms = node['arms']
        if not arms or arms[-1]['condition'] != literal(True):
            raise ValueError('Ordered exhaustive branch required')
        values = []
        for arm in arms:
            if arm['condition']['dtype'] != 'bool' or arm['value']['dtype'] != dtype:
                raise ValueError('Invalid branch types')
            values.append(ast.Tuple([bridge(arm['value']), bridge(arm['condition'])], ast.Load()))
        return ast.Call(ast.Name('Piecewise', ast.Load()), values, [])
    raise ValueError('Unresolved compile-time dependency: ' + kind)


def restore(node, dtype='f64', binding_types=None):
    """Import only the bridge grammar, retaining signed zeros and association."""
    return _restore(node,dtype,binding_types or {})


def _restore(node,dtype,binding_types):
    def restore(child,child_dtype='f64'):
        return _restore(child,child_dtype,binding_types)
    if isinstance(node, ast.Constant):
        if dtype == 'u64':
            result = {'kind': 'literal', 'dtype': 'u64', 'value': node.value}
            bridge(result)
            return result
        return literal(node.value)
    if isinstance(node, ast.Name):
        result = {'kind': 'input', 'dtype': binding_types.get(node.id,dtype), 'name': node.id}
        bridge(result)
        return result
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        if isinstance(node.operand, ast.Constant): return literal(-node.operand.value)
        return {'kind': 'neg', 'dtype': 'f64', 'arg': restore(node.operand)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return {'kind':'logical','dtype':'bool','operator':'not','args':[restore(node.operand,'bool')]}
    if isinstance(node, ast.BoolOp):
        return {'kind':'logical','dtype':'bool','operator':'and' if isinstance(node.op,ast.And) else 'or',
            'args':[restore(value,'bool') for value in node.values]}
    if isinstance(node, ast.BinOp):
        if isinstance(node.op,ast.Pow):
            exponent=ast.literal_eval(node.right)
            if isinstance(node.left,ast.Constant) and node.left.value==2 and type(exponent) is int and -1074<=exponent<=1023:
                return literal(math.ldexp(1.0,exponent))
            raise ValueError('Uncertified power requires explicit arithmetic lowering')
        operator = next((key for key, cls in BIN.items() if isinstance(node.op, cls)), None)
        if operator is None: raise ValueError('Uncertified CAS arithmetic')
        return {'kind': 'binary', 'dtype': 'f64', 'operator': operator,
                'args': [restore(node.left), restore(node.right)]}
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        operator = next((key for key, cls in CMP.items() if isinstance(node.ops[0], cls)), None)
        if operator is None: raise ValueError('Uncertified CAS comparison')
        def operand_type(value):
            if isinstance(value,ast.Name):return binding_types.get(value.id,'f64')
            return WORD[value.func.id][0] if isinstance(value, ast.Call) and value.func.id in WORD else 'f64'
        operand_dtype = 'u64' if 'u64' in (operand_type(node.left), operand_type(node.comparators[0])) else 'f64'
        return {'kind': 'compare', 'dtype': 'bool', 'operator': operator,
                'args': [restore(node.left, operand_dtype), restore(node.comparators[0], operand_dtype)]}
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in ('And','Or','Not'):
            return {'kind':'logical','dtype':'bool','operator':node.func.id.lower(),
                'args':[restore(value,'bool') for value in node.args]}
        if node.func.id == 'Piecewise':
            return {'kind': 'branch', 'dtype': dtype, 'arms': [
                {'value': restore(pair.elts[0], dtype), 'condition': restore(pair.elts[1], 'bool')}
                for pair in node.args]}
        if node.func.id in WORD:
            result_dtype, argument_types = WORD[node.func.id]
            if len(node.args) != len(argument_types): raise ValueError('Invalid word arity')
            result = {'kind': 'word', 'dtype': result_dtype, 'operator': node.func.id,
                      'args': [restore(arg, kind) for arg, kind in zip(node.args, argument_types)]}
            bridge(result)
            return result
        result = {'kind': 'numeric', 'dtype': 'f64', 'operator': node.func.id,
                  'args': [restore(x) for x in node.args]}
        bridge(result)
        return result
    raise ValueError('CAS produced an unsupported typed expression')


class StructuralCompiler:
    def __init__(self, inputs, *, weights=None, producers=None, functions=None,
                 domains=None, provenance=None, max_characters=1048576):
        self.inputs = decode(inputs)
        self.original_inputs = self.inputs
        if not isinstance(self.inputs,ScalarInputs):
            for name in self.inputs: bridge({'kind': 'input', 'dtype': 'f64', 'name': name})
        self.weights = copy.deepcopy(weights or {})
        self.producers = copy.deepcopy(producers or {})
        self.functions = copy.deepcopy(functions or {})
        self.domains = dict(domains or {})
        if any(name not in self.inputs for name in self.domains): raise ValueError('Uncertified interface domain')
        self.provenance = copy.deepcopy(provenance or {})
        # F64 is the effective arithmetic between explicit F32/BF16 boundaries.
        self.cas = StringCompiler(dtype='f64', max_characters=max_characters)
        self.events = []
        self.cache = {}
        self.active = set()
        self.serial = self.inputs.maximum+1 if isinstance(self.inputs,ScalarInputs) else max((int(name[1:]) for name in self.inputs), default=0)+1
        self.calls = set()

    def stabilize(self, expression, facts=()):
        bridge_ast = bridge(expression)
        binding_types={}
        def collect(value):
            if isinstance(value,dict):
                if value.get('kind') in ('input','local'):
                    previous=binding_types.setdefault(value['name'],value['dtype'])
                    if previous!=value['dtype']:raise ValueError('Inconsistent scalar binding type')
                for child in value.values():collect(child)
            elif isinstance(value,list):
                for child in value:collect(child)
        collect(expression)
        first = len(self.cas.events)
        condition_first = len(self.cas.condition_events)
        text = self.cas.stabilize(ast.unparse(bridge_ast), self.domains, facts=facts)
        result = restore(syntax(text), expression['dtype'],binding_types)
        bridge(result)
        if result['dtype'] != expression['dtype']: raise ValueError('CAS changed result type')
        self.events.append({'pass': 'factor-simplify-condition-fixed-point',
            'before': fingerprint(expression), 'after': fingerprint(result),
            'casPasses': self.cas.events[first:],
            'conditionPasses': self.cas.condition_events[condition_first:]})
        return result

    def compile(self, expression, facts=()):
        expression = copy.deepcopy(expression)
        key = (fingerprint(expression), facts)
        if key in self.cache: return copy.deepcopy(self.cache[key])
        if key in self.active: raise ValueError('Cyclic producer/function dependency')
        self.active.add(key)
        try:
            result = self._resolve(expression, facts)
            result = self.stabilize(result, facts)
            self.cache[key] = copy.deepcopy(result)
            return result
        finally:
            self.active.remove(key)

    def _resolve(self, node, facts):
        kind = node['kind']
        if kind == 'input':
            if node['name'] not in self.inputs: raise ValueError('External activation input')
            if node['name'] in self.original_inputs and node['dtype']!='f64':raise ValueError('Embedding input dtype mismatch')
            bridge(node)
            return node
        if kind == 'literal':
            bridge(node)
            return node
        if kind in ('weight', 'reference'):
            source = self.weights if kind == 'weight' else self.producers
            replacement = self.compile(source[node['name']], facts)
            if replacement['dtype'] != node['dtype']: raise ValueError('Substitution type mismatch')
            self.events.append({'pass': kind + '-substitution', 'name': node['name'],
                                'replacement': fingerprint(replacement)})
            return self.stabilize(replacement, facts)
        if kind == 'call':
            function = self.functions[node['name']]
            if len(node['args']) != len(function['parameters']): raise ValueError('Function arity mismatch')
            if len(set(function['parameters'])) != len(function['parameters']): raise ValueError('Duplicate parameter')
            if node['name'] in self.calls: raise ValueError('Recursive function')
            ports = self._ports(len(node['args']),[argument['dtype'] for argument in node['args']])
            body = copy.deepcopy(function['body'])
            for parameter, port in zip(function['parameters'], ports):
                body = self._bind(body, parameter, port)
            if self._parameters(body): raise ValueError('Unresolved function parameter')
            original_inputs = self.inputs
            self.inputs += tuple(port['name'] for port in ports)
            self.calls.add(node['name'])
            try:
                body = self.compile(body, facts)
                for parameter, port, argument in zip(function['parameters'], ports, node['args']):
                    if not self._contains(body, port['name']): continue
                    replacement = self.compile(argument, facts)
                    body = self._replace_input(body, port['name'], replacement)
                    body = self.stabilize(body, facts)
                    self.events.append({'pass': 'function-parameter-substitution',
                                        'function': node['name'], 'parameter': parameter})
                result = body
            finally:
                self.inputs = original_inputs
                self.calls.remove(node['name'])
            if any(self._contains(result, port['name']) for port in ports): raise ValueError('Pending function port')
            if result['dtype'] != node['dtype']: raise ValueError('Function result type mismatch')
            return result
        if kind == 'branch':
            arms = []
            remaining = facts
            for arm in node['arms']:
                condition = self.compile(arm['condition'], remaining)
                condition_ast = bridge(condition)
                truth = self.cas.branch_facts.truth(condition_ast, remaining)
                own = self.cas.branch_facts.assume(condition_ast, True, remaining)
                if truth is not False and own is not None:
                    value = self.compile(arm['value'], own)
                    arms.append({'condition': literal(True) if truth is True else condition, 'value': value})
                remaining = self.cas.branch_facts.assume(condition_ast, False, remaining)
                if remaining is None: break
            if not arms: raise ValueError('No valid branch')
            if len(arms) == 1 and arms[0]['condition'] == literal(True): return arms[0]['value']
            return {'kind': 'branch', 'dtype': node['dtype'], 'arms': arms}
        if (kind == 'numeric' and not facts and not self.domains and
            getattr(self, '_resolved_numeric_operands', True) and
            all(argument['kind'] == 'input' or
                (argument['kind'] == 'literal' and float(bridge(argument).value).is_integer())
                for argument in node['args'])):
            # Fractional constants retain the original rational canonicalization
            # path, so persisted producers remain identical across both passes.
            # No weight, function, branch or producer dependency is pending.
            # Validate each effective operand rather than inventing temporary
            # interfaces solely to replace them with those same scalars.
            bridge(node)
            for argument in node['args']:self._resolve(argument, facts)
            self.events.append({'pass':'resolved-numeric-operands',
                'operator':node['operator'],'operands':len(node['args']),
                'numericAssociationUnchanged':True})
            return self.stabilize(node, facts)
        if kind in ('binary', 'compare', 'numeric', 'word', 'logical'):
            arguments = node['args']
            fixed_coordinates = []
            if kind == 'numeric' and node['operator'] in ('MMA8F32','MMA8BF16','MMA8F32BF16'):
                bridge(node)  # Coordinates are structural compile-time literals.
                fixed_coordinates = arguments[-2:]
                arguments = arguments[:-2]
            ports = self._ports(len(arguments), [arg['dtype'] for arg in arguments])
            node['args'] = ports + fixed_coordinates
            current = self.stabilize(node, facts)
            for port, argument in zip(ports, arguments):
                if not self._contains(current, port['name']): continue
                replacement = self.compile(argument, facts)
                current = self._replace_input(current, port['name'], replacement)
                # Stabilize the entire effective expression after this dependency,
                # before resolving the next dependency, including common guards.
                current = self.stabilize(current, facts)
                self.events.append({'pass': 'dependency-substitution', 'port': port['name']})
            return current
        if kind == 'neg':
            node['arg'] = self.compile(node['arg'], facts)
            return node
        raise ValueError('Unsupported structural producer: ' + kind)

    def _ports(self, count, types=None):
        types = types or ['f64'] * count
        ports = [{'kind': 'input', 'dtype': types[i], 'name': f'X{self.serial+i}'} for i in range(count)]
        self.serial += count
        return ports

    @staticmethod
    def _contains(node, name):
        if isinstance(node, dict):
            return (node.get('kind') == 'input' and node.get('name') == name) or any(
                StructuralCompiler._contains(value, name) for value in node.values())
        return isinstance(node, list) and any(StructuralCompiler._contains(value, name) for value in node)

    @staticmethod
    def _replace_input(node, name, replacement):
        if isinstance(node, dict):
            if node.get('kind') == 'input' and node.get('name') == name:
                if node['dtype'] != replacement['dtype']: raise ValueError('Dependency type mismatch')
                return copy.deepcopy(replacement)
            return {key: StructuralCompiler._replace_input(value, name, replacement) for key, value in node.items()}
        if isinstance(node, list): return [StructuralCompiler._replace_input(value, name, replacement) for value in node]
        return node

    @staticmethod
    def _bind(node, name, replacement):
        if isinstance(node, dict):
            if node.get('kind') == 'parameter' and node.get('name') == name:
                if node['dtype'] != replacement['dtype']: raise ValueError('Parameter type mismatch')
                return copy.deepcopy(replacement)
            return {key: StructuralCompiler._bind(value, name, replacement) for key, value in node.items()}
        if isinstance(node, list): return [StructuralCompiler._bind(x, name, replacement) for x in node]
        return node

    @staticmethod
    def _parameters(node):
        if isinstance(node, dict):
            return node.get('kind') == 'parameter' or any(StructuralCompiler._parameters(v) for v in node.values())
        return isinstance(node, list) and any(StructuralCompiler._parameters(v) for v in node)

    def document(self, outputs):
        compiled = [self.compile(output) for output in outputs]
        nodes = {}
        def visit(value):
            if isinstance(value, dict) and 'kind' in value:
                nodes[fingerprint(value)] = value
            if isinstance(value, dict):
                for item in value.values(): visit(item)
            elif isinstance(value, list):
                for item in value: visit(item)
        visit(compiled)
        if any(value['kind'] == 'input' and value['name'] not in self.inputs for value in nodes.values()):
            raise ValueError('Temporary interface survived substitution')
        pending = sorted({value['operator'] for value in nodes.values() if value['kind'] == 'numeric'})
        return {'schemaVersion': 1, 'inputs': self.inputs.descriptor() if isinstance(self.inputs,ScalarInputs) else self.inputs, 'outputs': compiled,
            'provenance': self.provenance, 'passes': self.events,
            'uniqueReachableProducers': len(nodes), 'pendingNumericBoundaries': pending,
            'finalArtifactAdmitted': False}

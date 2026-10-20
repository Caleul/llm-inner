"""Build-time incorporation of typed Rust math bodies, preserving evaluation order.

Only supplied scalar functions and explicitly listed arithmetic intrinsics are
accepted. No runtime dispatch, activation arguments, or helper definitions are
introduced. Numerical certification of the supplied bodies remains separate.
"""
from dataclasses import dataclass
import re
from tree_sitter import Language, Parser
import tree_sitter_rust


@dataclass(frozen=True)
class MathFunction:
    parameters: tuple
    result_type: str
    body: str


class MathInliner:
    METHODS = {'to_bits', 'wrapping_add', 'wrapping_sub', 'wrapping_mul',
               'mul_add', 'abs', 'floor', 'div_euclid', 'is_finite', 'assume_init'}
    ASSOCIATED = {'f32::from_bits', 'f64::from_bits'}

    def __init__(self, source, *, type_locals=True):
        self.parser = Parser(Language(tree_sitter_rust.language()))
        self.functions = {}
        self.serial = 0
        if '__qwen_inline_' in source:
            raise ValueError('Reserved inliner identifier in source')
        data = source.encode()
        root = self.parse(data)
        for node in root.named_children:
            if node.type in ('attribute_item', 'line_comment', 'block_comment'):
                continue
            if node.type != 'function_item':
                raise ValueError('Only scalar math function definitions are admitted')
            name = self.text(data, node.child_by_field_name('name'))
            params = []
            for param in node.child_by_field_name('parameters').named_children:
                if param.type != 'parameter':
                    raise ValueError('Unsupported math parameter')
                pattern = param.child_by_field_name('pattern')
                if pattern.type != 'identifier':
                    raise ValueError('Simple parameter binding required')
                params.append((self.text(data, pattern), self.text(data, param.child_by_field_name('type'))))
            result = node.child_by_field_name('return_type')
            if result is None or name in self.functions:
                raise ValueError('Unique typed math function required')
            body = self.text(data, node.child_by_field_name('body'))
            self.functions[name] = MathFunction(tuple(params), self.text(data, result), body[1:-1])
        for spec in self.functions.values():
            self._validate_body(spec)
        if type_locals:
            self.functions={name:self._type_locals(spec) for name,spec in self.functions.items()}

    def _type_locals(self, spec):
        """Make already determined primitive types explicit, without casts.

        Leave ambiguous literals to Rust's original inference. This avoids a
        large growing trait-obligation forest in unrolled mathematical bodies.
        """
        prefix='fn __validation(){'
        data=(prefix+spec.body+'}').encode()
        body=self.parse(data).named_children[0].child_by_field_name('body')
        types=dict(spec.parameters);edits=[]
        def infer(node):
            if node is None:return None
            text=self.text(data,node)
            if node.type=='identifier':return types.get(text)
            if node.type=='type_cast_expression':return self.text(data,node.child_by_field_name('type'))
            if node.type in ('integer_literal','float_literal'):
                suffix=re.search(r'(f32|f64|u32|u64|i32|i64)$',text)
                return suffix[1] if suffix else None
            if node.type in ('parenthesized_expression','unary_expression'):
                return infer(node.named_children[-1])
            if node.type=='binary_expression':
                left=infer(node.child_by_field_name('left'));right=infer(node.child_by_field_name('right'))
                op=self.text(data,node.child_by_field_name('operator'))
                if op in ('==','!=','>','>=','<','<=','&&','||'):return 'bool'
                # Rust permits a different integer type for a shift count.
                # Its type cannot determine an unsuffixed left operand.
                if op in ('<<','>>'):return left
                return left or right
            if node.type=='call_expression':
                function=node.child_by_field_name('function');name=self.text(data,function)
                if name in self.functions:return self.functions[name].result_type
                if name in self.ASSOCIATED:return name.split('::')[0]
                if function.type=='field_expression':
                    value=infer(function.child_by_field_name('value'))
                    method=self.text(data,function.child_by_field_name('field'))
                    if method=='to_bits':return {'f32':'u32','f64':'u64'}.get(value)
                    if method=='is_finite':return 'bool'
                    return value
            return None
        def visit(node):
            if node.type=='block':
                previous=types.copy()
                for child in node.named_children:visit(child)
                types.clear();types.update(previous)
                return
            if node.type=='let_declaration':
                pattern=node.child_by_field_name('pattern');annotation=node.child_by_field_name('type')
                kind=self.text(data,annotation) if annotation else infer(node.child_by_field_name('value'))
                if kind:
                    types[self.text(data,pattern)]=kind
                    if annotation is None:edits.append((pattern.end_byte,(': '+kind).encode()))
            for child in node.named_children:visit(child)
        visit(body)
        for offset,text in sorted(edits,reverse=True):data=data[:offset]+text+data[offset:]
        return MathFunction(spec.parameters,spec.result_type,data[len(prefix):-1].decode())

    def _validate_body(self, spec):
        data = ('fn __validation(){' + spec.body + '}').encode()
        body = self.parse(data).named_children[0].child_by_field_name('body')
        bound = {name for name, _ in spec.parameters}
        forbidden = {'for_expression', 'while_expression', 'loop_expression',
                     'closure_expression', 'function_item', 'macro_invocation',
                     'static_item', 'const_item'}
        def bindings(node):
            if node.type in forbidden:
                raise ValueError('Runtime structure forbidden in scalar math: ' + node.type)
            if node.type == 'let_declaration':
                pattern = node.child_by_field_name('pattern')
                if pattern.type != 'identifier':
                    raise ValueError('Simple local math bindings required')
                bound.add(self.text(data, pattern))
            for child in node.named_children:bindings(child)
        bindings(body)
        def reads(node):
            if node.type in ('scoped_identifier', 'scoped_type_identifier'):
                name = self.text(data,node)
                if not name.startswith(('f32::','f64::','u32::','u64::','i32::','i64::')):
                    raise ValueError('External math symbol: ' + name)
                return
            if node.type == 'identifier':
                parent = node.parent
                is_call = parent.type == 'call_expression' and parent.child_by_field_name('function') == node
                if not is_call and self.text(data,node) not in bound:
                    raise ValueError('External math data dependency: ' + self.text(data,node))
            for child in node.named_children:reads(child)
        reads(body)

    @staticmethod
    def text(data, node):
        return data[node.start_byte:node.end_byte].decode()

    def parse(self, data):
        root = self.parser.parse(data).root_node
        if root.has_error:
            raise ValueError('Invalid Rust syntax in mathematical source')
        return root

    def expression(self, expression):
        # Every replacement is a lexical block. Reusing deterministic names
        # across disjoint expressions is hygienic and enables content sharing.
        self.serial = 0
        return self._expand(expression, ())

    def _expand(self, expression, stack):
        prefix = 'fn __validation() { let _result = '
        data = (prefix + expression + '; }').encode()
        root = self.parse(data)
        edits = []

        def visit(node):
            if node.type in ('closure_expression', 'async_block', 'macro_invocation'):
                raise ValueError('Only explicit mathematical expressions are admitted')
            if node.type == 'call_expression':
                function = node.child_by_field_name('function')
                name = self.text(data, function)
                if function.type == 'identifier':
                    if name not in self.functions:
                        raise ValueError('Unresolved mathematical helper: ' + name)
                    if name in stack:
                        raise ValueError('Recursive math dependency: ' + name)
                    spec = self.functions[name]
                    arguments = node.child_by_field_name('arguments').named_children
                    if len(arguments) != len(spec.parameters):
                        raise ValueError('Math argument count mismatch: ' + name)
                    arguments = [self._expand(self.text(data, a), stack) for a in arguments]
                    body = self._expand('{' + spec.body + '}', (*stack, name))[1:-1]
                    self.serial += 1
                    unique = f'__qwen_inline_{self.serial}'
                    # Evaluate ALL arguments before binding the original parameter
                    # names; otherwise a later argument can capture an earlier one.
                    bindings = ''.join(f'let {unique}_arg{i}: {kind} = {arg};'
                        for i, ((_, kind), arg) in enumerate(zip(spec.parameters, arguments)))
                    bindings += ''.join(f'let {param}: {kind} = {unique}_arg{i};'
                        for i, (param, kind) in enumerate(spec.parameters))
                    if self._has_return(body):
                        body = self._returns(body, unique)
                        replacement = ('({ let ' + unique + '_result: ' + spec.result_type
                            + " = '" + unique + ': { ' + bindings + body + ' }; '
                            + unique + '_result })')
                    else:
                        # No labelled block is needed
                        # without early returns. Typed arguments preserve the
                        # original parameter types; the typed result preserves literal rounding.
                        replacement = '({let ' + unique + '_result: ' + spec.result_type + ' = {' + bindings + body + '};' + unique + '_result})' 
                    edits.append((node.start_byte, node.end_byte, replacement.encode()))
                    return
                if function.type == 'field_expression':
                    method = self.text(data, function.child_by_field_name('field'))
                    if method not in self.METHODS:
                        raise ValueError('Uncertified method: ' + method)
                elif name not in self.ASSOCIATED:
                    raise ValueError('External mathematical call: ' + name)
            for child in node.named_children:
                visit(child)

        visit(root.child_by_field_name('body') if root.type == 'function_item' else root.named_children[0].child_by_field_name('body'))
        for start, end, replacement in sorted(edits, reverse=True):
            data = data[:start] + replacement + data[end:]
        return data[len(prefix.encode()):-3].decode()

    def _has_return(self, body):
        root = self.parse(('fn __validation(){' + body + '}').encode())
        pending = [root]
        while pending:
            node = pending.pop()
            if node.type == 'return_expression': return True
            pending.extend(node.named_children)
        return False

    def _returns(self, body, label):
        # A labelled block preserves early returns without calling a closure.
        data = ('fn __validation() {' + body + '}').encode()
        root = self.parse(data)
        edits = []

        def visit(node):
            if node.type == 'return_expression':
                edits.append((node.start_byte, node.start_byte + 6, ("break '" + label).encode()))
            for child in node.named_children:
                visit(child)

        visit(root)
        for start, end, replacement in sorted(edits, reverse=True):
            data = data[:start] + replacement + data[end:]
        return data[len('fn __validation() {'):-1].decode()

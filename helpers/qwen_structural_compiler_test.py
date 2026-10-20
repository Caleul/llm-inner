import ast
from fractions import Fraction
import json
import struct
import unittest

from direct_sympy_strings import Domain
from qwen_structural_compiler import StructuralCompiler, bridge, fingerprint, literal, restore


def input_node(name='X1'):
    return {'kind': 'input', 'dtype': 'f64', 'name': name}


def binary(operator, left, right):
    return {'kind': 'binary', 'dtype': 'f64', 'operator': operator, 'args': [left, right]}


def dependency(kind, name):
    return {'kind': kind, 'dtype': 'f64', 'name': name}


def run(node, x):
    code = compile(ast.fix_missing_locations(ast.Expression(bridge(node))), '<test>', 'eval')
    return eval(code, {'__builtins__': {}}, {'X1': x})


class StructuralCompilerTests(unittest.TestCase):
    def test_weight_function_and_intermediate_substitution_and_real_factoring(self):
        term = binary('add', input_node(), dependency('weight', 'w'))
        compiler = StructuralCompiler(('X1',), weights={'w': literal(2)},
            producers={'p': term}, functions={'double': {
                'parameters': ['a'], 'body': binary('add', dependency('parameter', 'a'), dependency('parameter', 'a'))}},
            domains={'X1': Domain(Fraction(1), Fraction(4), 0, True)})
        expression = {'kind': 'call', 'dtype': 'f64', 'name': 'double',
                      'args': [dependency('reference', 'p')]}
        document = json.loads(json.dumps(compiler.document([expression])))
        result = document['outputs'][0]
        self.assertEqual(result['operator'], 'mul')
        for value in range(1, 5): self.assertEqual(run(result, value), 2*(value+2))
        self.assertFalse(document['finalArtifactAdmitted'])
        self.assertTrue(any(event['pass'] == 'weight-substitution' for event in document['passes']))
        self.assertTrue(any('certified' in row for event in document['passes']
            for row in event.get('casPasses', [])))
        self.assertEqual(fingerprint(compiler.compile(result)), fingerprint(result))

    def test_repeated_condition_discards_unreachable_missing_producer(self):
        guard = {'kind': 'compare', 'dtype': 'bool', 'operator': 'gt',
                 'args': [input_node(), literal(0)]}
        inner = {'kind': 'branch', 'dtype': 'f64', 'arms': [
            {'condition': guard, 'value': literal(7)},
            {'condition': literal(True), 'value': dependency('reference', 'missing')}]}
        outer = {'kind': 'branch', 'dtype': 'f64', 'arms': [
            {'condition': guard, 'value': inner},
            {'condition': literal(True), 'value': literal(8)}]}
        result = StructuralCompiler(('X1',)).document([outer])['outputs'][0]
        self.assertNotIn('missing', json.dumps(result))
        self.assertEqual(result['arms'][0]['value'], literal(7))

    def test_ieee_cancellation_and_signed_zero_are_not_real_algebra(self):
        expression = binary('sub', binary('add', input_node(), literal(2**53)), literal(2**53))
        result = StructuralCompiler(('X1',)).compile(expression)
        self.assertEqual(run(result, 1.0), 0.0)
        self.assertNotEqual(result, input_node())
        negative_zero = literal(-0.0)
        restored = StructuralCompiler(('X1',)).compile(negative_zero)
        self.assertEqual(restored['bits'], '8000000000000000')
        self.assertEqual(struct.pack('>d', run(restored, 0.0)).hex(), '8000000000000000')

    def test_numeric_rounding_boundary_is_explicit_and_not_admitted(self):
        numeric = {'kind': 'numeric', 'dtype': 'f64', 'operator': 'R32',
                   'args': [binary('add', input_node(), literal(0.1))]}
        compiler = StructuralCompiler(('X1',))
        result = compiler.document([numeric])
        self.assertEqual(result['pendingNumericBoundaries'], ['R32'])
        self.assertEqual(result['outputs'][0]['kind'], 'numeric')
        self.assertEqual(restore(bridge(result['outputs'][0])), result['outputs'][0])

    def test_modular_word_factoring_preserves_overflow_bits(self):
        expression = restore(ast.parse('U64Add(U64Mul(Bits64(X1),3),U64Mul(Bits64(X1),7))', mode='eval').body)
        compiler = StructuralCompiler(('X1',))
        result = compiler.compile(expression)
        self.assertEqual(ast.unparse(bridge(result)), 'U64Mul(10, Bits64(X1))')
        self.assertEqual(result['dtype'], 'u64')
        original = compile(ast.fix_missing_locations(ast.Expression(bridge(expression))), '<word>', 'eval')
        factored = compile(ast.fix_missing_locations(ast.Expression(bridge(result))), '<word>', 'eval')
        functions = {'__builtins__': {}, 'Bits64': lambda x: struct.unpack('>Q', struct.pack('>d', x))[0],
            'U64Add': lambda a,b: (a+b) % 2**64, 'U64Mul': lambda a,b: (a*b) % 2**64}
        for bits in (0, 2**63, 0x7ff8000000000001, 0xffffffffffffffff, 0x3ff0000000000000):
            values = {'X1': struct.unpack('>d', struct.pack('>Q', bits))[0]}
            self.assertEqual(eval(original, functions, values), eval(factored, functions, values))

    def test_cycles_external_inputs_and_type_changes_fail_closed(self):
        reference = dependency('reference', 'p')
        with self.assertRaises(ValueError):
            StructuralCompiler(('X1',), producers={'p': reference}).compile(reference)
        with self.assertRaises(ValueError):
            StructuralCompiler(('X1',)).compile(input_node('X2'))
        with self.assertRaises(ValueError):
            bridge(binary('add', literal(True), literal(2)))
        with self.assertRaises(ValueError): literal(float('inf'))


if __name__ == '__main__': unittest.main()

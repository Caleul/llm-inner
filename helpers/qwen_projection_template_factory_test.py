import ast
import unittest
from types import SimpleNamespace
from direct_sympy_strings import syntax
from qwen_stream_projection import GlobalProducers,_template_factory

class ProjectionTemplateFactoryTests(unittest.TestCase):
    def test_factory_matches_simultaneous_original_binding(self):
        templates=['FMA32(X999999900,X999999901,X999999902)',
                   'RBF16(R32(X999999900+X999999901))',
                   'Piecewise((R32(X999999900),X999999901<0.0),(R32(X999999902),True))']
        builder=GlobalProducers(SimpleNamespace(intern=lambda node:ast.dump(node,include_attributes=False)),())
        for template in templates:
            for values in (('X999999901','1.0078125','X12'),('X5','-0.0','R32(X7)')):
                replacements={f'X{999999900+i}':syntax(value) for i,value in enumerate(values)}
                class Bind(ast.NodeTransformer):
                    def visit_Name(self,node):return replacements.get(node.id,node)
                expected=ast.dump(Bind().visit(syntax(template)),include_attributes=False)
                self.assertEqual(builder.operation(template,*values),expected)
        factory=_template_factory(templates[0]);one=factory({});one.args.clear()
        self.assertEqual(len(factory({}).args),3)
        self.assertLessEqual(_template_factory.cache_info().maxsize,256)

if __name__=='__main__':unittest.main()

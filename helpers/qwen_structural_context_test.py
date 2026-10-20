import unittest
from qwen_context_specialization import Geometry
from qwen_structural_compiler import literal
from qwen_structural_context import domain,specialize


class StructuralContextTests(unittest.TestCase):
    def test_whole_domain_is_exclusive_and_last_embedding_is_fixed(self):
        lengths=domain({'text_config':{'max_position_embeddings':262144}})
        self.assertEqual((lengths[0],lengths[-1],len(lengths)),(1,262143,262143))
        expression={'kind':'embedding','dtype':'f64','position':{'kind':'geometry','dtype':'u64','name':'last_position'},'coordinate':5119}
        self.assertEqual(specialize(expression,Geometry(1))['name'],'X5120')
        self.assertEqual(specialize(expression,Geometry(262143))['name'],'X1342172160')
        with self.assertRaises(ValueError):Geometry(262144)

    def test_compile_time_mask_removes_absent_embedding_without_zero_padding(self):
        expression={'kind':'branch','dtype':'f64','arms':[
            {'condition':{'kind':'causal','dtype':'bool','query':0,'key':1},
             'value':{'kind':'embedding','dtype':'f64','position':1,'coordinate':0}},
            {'condition':literal(True),'value':literal(7)}]}
        self.assertEqual(specialize(expression,Geometry(1)),literal(7))
        with self.assertRaises(ValueError):specialize(expression['arms'][0]['value'],Geometry(1))


if __name__=='__main__':unittest.main()

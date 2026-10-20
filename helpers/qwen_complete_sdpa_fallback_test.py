"""Generator integration smoke; opaque producers cannot certify model parity."""
import collections
import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import qwen_complete_sdpa_fallback as fallback

class FallbackIntegrationTests(unittest.TestCase):
    def test_all_positions_and_dimensions_generated_with_native_matrix_boundary(self):
        n=16;calls=collections.Counter();serial=0
        class Builder:
            def __init__(self,*args):pass
            def operation(self,template,*operands):
                nonlocal serial
                serial+=1;calls[template.split('(',1)[0]]+=1
                return 'P'+str(serial)
            def add(self,a,b):return self.operation('R32(X999999900+X999999901)',a,b)
        q=tuple(tuple('Q'+str(p*6144+i) for i in range(6144)) for p in range(n))
        k=tuple(tuple('K'+str(p*1024+i) for i in range(1024)) for p in range(n))
        v=tuple(tuple('V'+str(p*1024+i) for i in range(1024)) for p in range(n))
        with patch.object(fallback,'GlobalProducers',Builder):
            result=fallback.lower(SimpleNamespace(db=contextlib.nullcontext()),q,k,v,query_heads=24,kv_heads=4,head_width=256,scale=.0625,causal=True)
        self.assertEqual(len(result),n)
        self.assertTrue(all(len(row)==6144 for row in result))
        self.assertEqual(len({value for row in result for value in row}),n*6144)
        self.assertGreater(calls['MMA8F32'],0)
        self.assertEqual(calls['Dot4F32'],0)
        self.assertEqual(calls['FastExp32'],n*24*128)
        # Unsupported fused dispatch must fail before generating any producer.
        with self.assertRaises(ValueError):fallback.lower(None,[None]*2048,[],[],query_heads=24,kv_heads=4,head_width=256,scale=.0625,causal=True)

if __name__=='__main__':unittest.main()

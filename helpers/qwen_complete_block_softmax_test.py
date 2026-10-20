import unittest
from qwen_complete_block_softmax import lower

class BlockSoftmaxTests(unittest.TestCase):
    def test_group_boundary_keeps_every_input_and_native_four_read_slots(self):
        class Builder:
            def __init__(self):self.calls=[]
            def operation(self,template,*operands):
                self.calls.append((template,operands));return 'P'+str(len(self.calls))
            def add(self,a,b):return self.operation('R32(X999999900+X999999901)',a,b)
        for n in (1,128,129,2047,4096):
            b=Builder();inputs=tuple('I'+str(i) for i in range(n));outputs=lower(b,inputs)
            self.assertEqual(len(outputs),n)
            self.assertEqual(sum(t=='FastExp32(X999999900)' for t,args in b.calls),((n+127)//128)*128)
            used={arg for template,args in b.calls for arg in args}
            self.assertTrue(set(inputs)<=used)
            self.assertEqual(sum(t=='RBF16(R32(X999999900*X999999901))' for t,args in b.calls),n)
        for values in ([],['X']*4097):
            with self.assertRaises(ValueError):lower(Builder(),values)

if __name__=='__main__':unittest.main()

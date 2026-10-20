import struct,unittest
from direct_sympy_scalar import ScalarProgram
from qwen_rms_checkpoint import pin_gamma

class Reader:
    def __init__(self,words=(0x3f80,0x3f00)):
        self.tensors={'norm.weight':(struct.pack('<2H',*words),0,{'dtype':'BF16','shape':[2]})}

def fixture():
    return ScalarProgram(('X1','X2'),(('X3','R32(X1 * X1)'),('X4','R32(X2 * X2)'),('X5','R32(X3 + X4)'),('X6','RMSRSqrt32(X5)'),
        ('X7','R32(X1 * X6)'),('X8','RBF16(X7)'),('X9','R32(1.0 * X8)'),('X10','RBF16(X9)'),
        ('X11','R32(X2 * X6)'),('X12','RBF16(X11)'),('X13','R32(0.5 * X12)'),('X14','RBF16(X13)')),('X10','X14')).validate()

class RmsCheckpointTests(unittest.TestCase):
    def test_stale_checkpoint_gamma_is_rejected(self):
        old=fixture();program,report=pin_gamma(old,Reader(),'norm.weight')
        self.assertEqual(program,old);self.assertEqual(report['gammaCoordinates'],2)
        with self.assertRaises(ValueError):pin_gamma(old,Reader((0x3f80,0x3e80)),'norm.weight')
        definitions=list(old.definitions);definitions[5]=('X8','R32(X7)')
        with self.assertRaises(ValueError):pin_gamma(ScalarProgram(old.inputs,tuple(definitions),old.outputs),Reader(),'norm.weight')
    def test_retarget_preserves_association_zero_multiplication_and_bf16_boundary(self):
        old=fixture();new,_=pin_gamma(old,Reader((0,0xbf80)),'norm.weight',retarget=True)
        changed=[name for (name,a),(_,b) in zip(old.definitions,new.definitions) if a!=b]
        self.assertEqual(changed,['X9','X13']);definitions=dict(new.definitions)
        self.assertEqual(definitions['X9'],'R32(0.0 * X8)')
        self.assertEqual(definitions['X13'],'R32(-1.0 * X12)')
        self.assertEqual(definitions['X8'],'RBF16(X7)');self.assertEqual(new.outputs,old.outputs)

if __name__=='__main__':unittest.main()

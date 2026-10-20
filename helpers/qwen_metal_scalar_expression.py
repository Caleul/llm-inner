"""Explicit Metal QMV numerical semantics; compiler-only packed-product rewrite.

All-input BF16 representation is an explicit standalone QMV input contract.
This does not certify other Qwen operators or the complete model.
"""
import ast,math,struct
from fractions import Fraction
from functools import lru_cache
from qwen_scalar_rust import QwenScalarExpression

METAL_QMV_MATH = '''
#[inline(always)] fn metal_f32(x:f32)->f32 {let bits=x.to_bits();if bits&0x7fffffff>0x7f800000 {f32::from_bits(0x7fc00000)}else if bits&0x7fffffff<0x00800000 {f32::from_bits(bits&0x80000000)}else{x}}
#[inline(always)] fn metal_add(a:f64,b:f64)->f64 {metal_f32(metal_f32(a as f32)+metal_f32(b as f32)) as f64}
#[inline(always)] fn metal_sub(a:f64,b:f64)->f64 {metal_f32(metal_f32(a as f32)-metal_f32(b as f32)) as f64}
#[inline(always)] fn metal_mul(a:f64,b:f64)->f64 {metal_f32(metal_f32(a as f32)*metal_f32(b as f32)) as f64}
#[inline(always)] fn metal_div(a:f64,b:f64)->f64 {metal_f32(metal_f32(a as f32)/metal_f32(b as f32)) as f64}
#[inline(always)] fn metal_fma(a:f64,b:f64,c:f64)->f64 {metal_f32(metal_f32(a as f32).mul_add(metal_f32(b as f32),metal_f32(c as f32))) as f64}
#[inline(always)] fn metal_bf16(a:f64)->f64 {let x=a as f32;let w=x.to_bits();if w&0x7fffffff>0x7f800000 {f32::from_bits(0x7fc00000) as f64}else{f32::from_bits(w.wrapping_add(0x7fff+((w>>16)&1))&0xffff0000) as f64}}
#[inline(always)] fn metal_packed_product(x:f64,d:f64,q:f64)->f64 {let x=x as f32;if x.to_bits()&0x7fffffff<((d as f32)*f32::MIN_POSITIVE).to_bits(){f32::from_bits(x.to_bits()&0x80000000) as f64}else{metal_mul(x as f64,q)}}
'''

FUSED_MATH='''
#[inline(always)] fn metal_packed_accumulate(x:f64,d:f64,q:f64,threshold:f64,acc:f64)->f64 {
let x=x as f32;let word=x.to_bits();let magnitude=word&0x7fffffff;
if magnitude>=0x7f800000 {return metal_fma(x as f64,q,acc);}
if magnitude<((d as f32)*f32::MIN_POSITIVE).to_bits(){return metal_add(f32::from_bits(word&0x80000000) as f64,acc);}
if magnitude>=(threshold as f32).to_bits(){return metal_add(f32::from_bits((word&0x80000000)|0x7f800000) as f64,acc);}
metal_fma(x as f64,q,acc)
}
'''

METAL_QMV_MATH += FUSED_MATH

def branchless_rounding_source():
 """Equivalent word selections; no new floating-point arithmetic or tables.

 The flush and NaN predicates are disjoint. Wrapping masks select exactly
 the same IEEE words as the original if/else, including both signed zeros.
 """
 old_f32=METAL_QMV_MATH.splitlines()[1]
 old_bf16=next(line for line in METAL_QMV_MATH.splitlines() if 'fn metal_bf16(' in line)
 f32_body='''#[inline(always)] fn metal_f32(x:f32)->f32 {
let word:u32=x.to_bits();let magnitude:u32=word&0x7fffffffu32;
let nan:u32=0u32.wrapping_sub((magnitude>0x7f800000u32) as u32);
let flush:u32=0u32.wrapping_sub((magnitude<0x00800000u32) as u32);
let value:u32=(word&!flush)|((word&0x80000000u32)&flush);
f32::from_bits((value&!nan)|(0x7fc00000u32&nan))
}'''
 bf16_body='''#[inline(always)] fn metal_bf16(a:f64)->f64 {
let word:u32=(a as f32).to_bits();
let nan:u32=0u32.wrapping_sub(((word&0x7fffffffu32)>0x7f800000u32) as u32);
let rounded:u32=word.wrapping_add(0x7fffu32+((word>>16u32)&1u32))&0xffff0000u32;
f32::from_bits((rounded&!nan)|(0x7fc00000u32&nan)) as f64
}'''
 return METAL_QMV_MATH.replace(old_f32,f32_body).replace(old_bf16,bf16_body)

@lru_cache(maxsize=16)
def packed_overflow_threshold(q):
 q=int(q)
 if not q:return math.inf
 lo=0;hi=0x7f80
 while lo<hi:
  mid=(lo+hi)//2;v=struct.unpack(">f",struct.pack(">I",mid<<16))[0]
  if Fraction(v)*q>=2**128:hi=mid
  else:lo=mid+1
 return struct.unpack(">f",struct.pack(">I",lo<<16))[0]

def call(node,name):
 return isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id==name

def number(node):
 try:
  value=ast.literal_eval(node)
  return value if type(value) in (float,int) else None
 except (ValueError,TypeError):return None

class MetalQMVExpression(QwenScalarExpression):
 def __init__(self,inputs,definitions,*,bf16_inputs=False,normal_f32_names=()):
  super().__init__(inputs,definitions);self.normal_f32_names=set(normal_f32_names);self.bf16_inputs=set(inputs) if bf16_inputs else set();self.eliminated_divisions=0;self.eliminated_unit_gamma_operations=0
 def normal_f32(self,node):
  # A certified Metal boundary returns canonical NaN, normal F32, signed
  # zero, or infinity. Such an operand is unchanged by another boundary.
  if isinstance(node,ast.Name):return node.id in self.normal_f32_names
  if call(node,'R32') or call(node,'FMA32') or call(node,'MetalPackedProduct') or call(node,'MetalPackedAccumulate'):return True
  if call(node,'RBF16') and len(node.args)==1:return self.normal_f32(node.args[0])
  value=number(node)
  if value is None:return False
  try:
   f32=struct.unpack('>f',struct.pack('>f',value))[0]
   return f32==value and (f32==0 or abs(f32)>=2**-126)
  except (OverflowError,struct.error):return False
 def f32_operand(self,node):
  value='('+self.emit(node,'f64')[1]+') as f32'
  return '('+value+')' if self.normal_f32(node) else 'metal_f32('+value+')'
 def normal_bf16(self,node):
  # Explicit Metal F32 boundaries flush subnormals before BF16 rounding.
  return call(node,'RBF16') and len(node.args)==1 and (call(node.args[0],'R32') or call(node.args[0],'FMA32') or isinstance(node.args[0],ast.BinOp))
 def unit_gamma(self,node):
  if not call(node,'RBF16') or len(node.args)!=1 or not call(node.args[0],'R32'):return None
  product=node.args[0].args[0]
  if not isinstance(product,ast.BinOp) or not isinstance(product.op,ast.Mult):return None
  for coefficient,value in [(product.left,product.right),(product.right,product.left)]:
   if number(coefficient)==1 and self.normal_bf16(value):
    self.eliminated_unit_gamma_operations+=2
    return self.emit(value,'f64')[1]
 def packed_product(self,node):
  if not call(node,'R32') or len(node.args)!=1:return None
  body=node.args[0]
  if not isinstance(body,ast.BinOp) or not isinstance(body.op,ast.Mult) or not call(body.left,'R32'):return None
  inner=body.left.args[0]
  if not isinstance(inner,ast.BinOp) or not isinstance(inner.op,ast.Div):return None
  d=number(inner.right);c=number(body.right)
  if d not in (16,256,4096) or c is None:return None
  q=c/d
  if q not in range(16):return None
  x=inner.left
  if not (call(x,'RBF16') or isinstance(x,ast.Name) and x.id in self.bf16_inputs):return None
  self.eliminated_divisions+=1
  return 'metal_packed_product('+self.emit(x,'f64')[1]+','+repr(float(d))+','+repr(float(q))+')'
 def rounded_operand(self,node):
  if isinstance(node,ast.BinOp) and type(node.op) in (ast.Add,ast.Sub,ast.Mult,ast.Div):
   fn={ast.Add:'metal_add',ast.Sub:'metal_sub',ast.Mult:'metal_mul',ast.Div:'metal_div'}[type(node.op)]
   if self.normal_f32(node.left) or self.normal_f32(node.right):
    op={ast.Add:'+',ast.Sub:'-',ast.Mult:'*',ast.Div:'/'}[type(node.op)]
    return '(metal_f32('+self.f32_operand(node.left)+op+self.f32_operand(node.right)+') as f64)'
   return fn+'('+self.emit(node.left,'f64')[1]+','+self.emit(node.right,'f64')[1]+')'
  if self.normal_f32(node):return self.emit(node,'f64')[1]
  return '(metal_f32(('+self.emit(node,'f64')[1]+') as f32) as f64)'
 def emit(self,node,expected=None):
  if call(node,'MetalPackedAccumulate'):
   if len(node.args)!=4:raise ValueError('Invalid certified packed accumulation')
   d=number(node.args[1]);q=number(node.args[2])
   if d not in (16,256,4096) or q not in range(16):raise ValueError('Uncertified packed accumulation geometry')
   threshold=packed_overflow_threshold(q)
   literal='f64::INFINITY' if math.isinf(threshold) else repr(threshold)
   args=[self.emit(x,'f64')[1] for x in node.args]
   return 'f64','metal_packed_accumulate('+','.join(args[:3]+[literal,args[3]])+')'
  if call(node,'MetalPackedProduct'):
   if len(node.args)!=3:raise ValueError('Invalid certified packed product')
   if number(node.args[1]) not in (16,256,4096) or number(node.args[2]) not in range(16):raise ValueError('Uncertified packed-product geometry')
   return 'f64','metal_packed_product('+','.join(self.emit(x,'f64')[1] for x in node.args)+')'
  if call(node,'R32'):
   if len(node.args)!=1:raise ValueError('Invalid Metal rounding')
   packed=self.packed_product(node)
   return 'f64',packed or self.rounded_operand(node.args[0])
  if call(node,'RBF16'):
   if len(node.args)!=1:raise ValueError('Invalid Metal BF16 conversion')
   identity=self.unit_gamma(node)
   if identity is not None:return 'f64',identity
   value=self.rounded_operand(node.args[0]) if isinstance(node.args[0],ast.BinOp) else self.emit(node.args[0],'f64')[1]
   return 'f64','metal_bf16('+value+')'
  if call(node,'FMA32'):
   if len(node.args)!=3:raise ValueError('Invalid Metal FMA')
   if any(self.normal_f32(x) for x in node.args):
    a,b,c=(self.f32_operand(x) for x in node.args)
    return 'f64','(metal_f32('+a+'.mul_add('+b+','+c+')) as f64)'
   return 'f64','metal_fma('+','.join(self.emit(x,'f64')[1] for x in node.args)+')'
  return super().emit(node,expected)

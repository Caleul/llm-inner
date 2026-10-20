"""Generate the fixed MLX Threefry key sequence and scalar/vector uniform draws.

Normalization, filters, Gumbel-max and native floating arithmetic are separate required
parts of the final sampler. Key parity is not sampling or whole-model parity.
"""

def emit():
    lines=['fn threefry_key(key:[u32;2],count:[u32;2])->[u32;2]{',
           'let ks=[key[0],key[1],key[0]^key[1]^0x1bd11bda];',
           'let mut a=count[0].wrapping_add(ks[0]);let mut b=count[1].wrapping_add(ks[1]);']
    rotations=((13,15,26,6),(17,29,16,24))
    for stage in range(5):
        for rotation in rotations[stage%2]:
            lines.extend(['a=a.wrapping_add(b);',f'b=b.rotate_left({rotation})^a;'])
        lines.extend([f'a=a.wrapping_add(ks[{(stage+1)%3}]);',f'b=b.wrapping_add(ks[{(stage+2)%3}]).wrapping_add({stage+1});'])
    lines.extend(['[a,b]}',
        'struct FrozenSamplingKey([u32;2]);',
        'impl FrozenSamplingKey{',
        'fn new()->Self{Self([(SEED>>32) as u32,SEED as u32])}',
        'fn next_draw_key(&mut self)->[u32;2]{',
        'let first=threefry_key(self.0,[0,2]);let second=threefry_key(self.0,[1,3]);',
        'self.0=[first[0],second[0]];',
        '[first[1],second[1]]',
        '}',
        'fn scalar_uniform_word(&mut self)->u32{threefry_key(self.next_draw_key(),[0,0])[0]}',
        'fn vector_uniform_f32(&mut self)->Vec<f32>{',
        'let key=self.next_draw_key();let mut result=vec![0.0;248320];',
        'for i in 0..124160u32{let words=threefry_key(key,[i,i+124160]);',
        'result[i as usize]=((words[0] as f32)/4294967296.0f32).min(f32::from_bits(0x3f7fffff));',
        'result[i as usize+124160]=((words[1] as f32)/4294967296.0f32).min(f32::from_bits(0x3f7fffff));}',
        'result',
        '}',
        'fn scalar_uniform_f32(&mut self)->f32{',
        'let value=(self.scalar_uniform_word() as f32)/4294967296.0f32;',
        'value.min(f32::from_bits(0x3f7fffff))',
        '}}'])
    return '\n'.join(lines)+'\n'

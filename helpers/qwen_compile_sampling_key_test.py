import tempfile
import subprocess
import unittest
from pathlib import Path
from qwen_compile_sampling_key import emit

class SamplingKeyTests(unittest.TestCase):
    def test_fixed_key_sequence_matches_pinned_mlx_metal_seed42_readback(self):
        # Fresh MLX0.32.3 Metal readback; scope is keys/uniforms, not sampling.
        states=[([2465931498,3679230171],.9145736694335938),([3164236999,3984487275],.42094746232032776),([1536900715,689864229],.010772958397865295),([4249898905,2425127087],.671694278717041)]
        source='const SEED:u64=42;\n'+emit()+'\nfn main(){let mut rng=FrozenSamplingKey::new();'
        for state,value in states:
            source+=f'let word=rng.scalar_uniform_word();assert_eq!(rng.0,{state});let value=(word as f32/(u32::MAX as f32)).min(f32::from_bits(0x3f7fffff));assert_eq!(value.to_bits(),({value}f32).to_bits());'
        source+='}'
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'rng.rs';path.write_text(source)
            subprocess.run(['rustc',str(path),'-o',str(root/'rng')],check=True,capture_output=True)
            subprocess.run([str(root/'rng')],check=True,capture_output=True)

if __name__=='__main__':unittest.main()

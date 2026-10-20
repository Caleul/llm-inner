import tempfile,unittest
from pathlib import Path
from qwen_embedded_projection import emit

class Reader:
    def __init__(self):
        self.tensors={}
        for suffix,dtype,shape,size in [('weight','U32',[2,64],512),('scales','BF16',[2,8],32),('biases','BF16',[2,8],32)]:
            self.tensors['matrix.'+suffix]=(bytes(size),0,{'dtype':dtype,'shape':shape,'data_offsets':[0,size]})

class OwningProjectionTests(unittest.TestCase):
    def test_constant_cache_excludes_inference_buffers(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);archive=root/'compiled.archive';archive.write_bytes(b'fixture')
            decl,body,report=emit(Reader(),'matrix.weight',archive,root,512,2,cache_constants=True)
            init=body[body.index('get_or_init'):body.index('let device=handles')]
            self.assertIn('coeff1_bytes=include_bytes!',init)
            self.assertNotIn('incoming',init);self.assertNotIn('outgoing',init);self.assertNotIn('input.',init)
            self.assertIn('[incoming,outgoing,queue]',body)
            self.assertIn('newBufferWithBytes:length:options:"),input.as_ptr()',body)
            self.assertNotIn('newLibraryWithSource',body);self.assertNotIn('send_set_bytes(encoder',body)
            self.assertIn('outgoing,0,4',body);self.assertIn('width:2*32',body)
            self.assertTrue(report['immutableConstantsCached']);self.assertFalse(report['persistentActivationCache'])
    def test_verified_reuse_and_mutated_leaf_rejection(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);archive=root/'compiled.archive';archive.write_bytes(b'fixture')
            original=root/'original';original.mkdir();reader=Reader();sources={}
            for name,(data,start,info) in reader.tensors.items():
                path=original/name;path.write_bytes(data);sources[hashlib.sha256(data).hexdigest()]=path
            target=root/'new';target.mkdir()
            _,body,report=emit(reader,'matrix.weight',archive,target,512,2,coefficient_sources=sources)
            self.assertTrue(report['compileTimeCoefficientReuse']);self.assertFalse(list(target.iterdir()))
            for path in sources.values():self.assertIn(str(path.resolve()),body)
            next(iter(sources.values())).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'differs from checkpoint'):
                emit(reader,'matrix.weight',archive,target,512,2,coefficient_sources=sources)
            with self.assertRaisesRegex(ValueError,'Missing certified'):
                emit(reader,'matrix.weight',archive,target,512,2,coefficient_sources={})

    def test_wrong_checkpoint_dtype_or_geometry_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);archive=root/'compiled.archive';archive.write_bytes(b'fixture')
            for width,rows in [(1024,2),(512,3)]:
                with self.assertRaises(ValueError):emit(Reader(),'matrix.weight',archive,root,width,rows)
            reader=Reader();reader.tensors['matrix.weight'][2]['dtype']='BF16'
            with self.assertRaises(ValueError):emit(reader,'matrix.weight',archive,root,512,2)

if __name__=='__main__':unittest.main()

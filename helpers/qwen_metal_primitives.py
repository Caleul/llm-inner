"""Compile numerical primitives once and embed their executable archives.

Shader source is used only by this build command. The emitted Rust executable
loads incorporated compiled bytes and calls only Apple system frameworks.
"""
import argparse
import hashlib
import json
from pathlib import Path
from qwen_compiled_metal_exp import source as rust_source
from qwen_self_contained_run import timed


def source(primitive):
    if primitive=='exp':operation='output[i]=metal::precise::exp(input[i]);'
    elif primitive=='sigmoid':operation='float x=input[i];float y=1.0f/(1.0f+metal::precise::exp(metal::abs(x)));output[i]=x<0.0f?y:1.0f-y;'
    else:raise ValueError('Only numerically replayed exp and sigmoid primitives admitted')
    return '#include <metal_stdlib>\nusing namespace metal;\nkernel void qwen_archive_'+primitive+'(device const float* input [[buffer(0)]],device float* output [[buffer(1)]],uint i [[thread_position_in_grid]]){'+operation+'}\n'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive_compiler',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--primitive',choices=('exp','sigmoid'),default='exp');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    metal=a.output/(a.primitive+'.metal');metal.write_text(source(a.primitive));archive=a.output/(a.primitive+'.archive')
    _,compile_archive=timed([str(a.archive_compiler.resolve()),str(metal),str(archive),'qwen_archive_'+a.primitive,'qwen.primitive.'+a.primitive],stderr_path=a.output/'archive.log',timeout=300)
    rust=a.output/(a.primitive+'.rs');text=rust_source(archive).replace('v_Expfloat32float32','qwen_archive_'+a.primitive);rust.write_text(text)
    binary=a.output/a.primitive;_,compile_report=timed(['rustc','--edition=2021','--cap-lints','allow',str(rust),'-o',str(binary)],stderr_path=a.output/'compile.log',timeout=300)
    report={'scope':'Compiled '+a.primitive+' F32 primitive, not whole model','wholeModelAdmitted':False,'primitive':a.primitive,
        'runtimeShaderCompilation':False,'externalLibraryReadAtRuntime':False,'compileArchive':compile_archive,'compile':compile_report,
        'shaderSourceSha256':hashlib.sha256(metal.read_bytes()).hexdigest(),'compiledArchiveSha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
        'binaryBytes':binary.stat().st_size,'binarySha256':hashlib.sha256(binary.read_bytes()).hexdigest()}
    (a.output/'emission.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

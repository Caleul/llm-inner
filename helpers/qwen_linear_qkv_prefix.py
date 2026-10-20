"""Build-time convolution/QK normalization for all first-layer QKV channels.

Input producers are a component boundary; the final owner must bind them to
its own embedded projections before any original-input closure claim.
"""
import hashlib
from pathlib import Path
from qwen_arm_store_output import write_arm_store_output
from qwen_compile_store import CompileStore
from qwen_causal_convolution import convolution
from qwen_qk_normalization import normalize


def emit(reader,output,*,layer=0):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    inputs=tuple(f'X{i+1}' for i in range(10240))
    prefix=f'language_model.model.layers.{layer}.linear_attn.';tensor=prefix+'conv1d.weight'
    data,start,info=reader.tensors[tensor]
    if info['shape']!=[10240,4,1]:raise ValueError('Complete first convolution required')
    raw=bytes(data[start:start+10240*4*2])
    provenance={'dtype':'BF16','scope':'One-position full convolution/QK component',
        'weightsSha256':hashlib.sha256(raw).hexdigest(),'generatorSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    database=output/'compiler.sqlite'
    with CompileStore(database,inputs,provenance) as store:
        values=convolution(store,reader,tensor,(inputs,))[0]
        q,k=normalize(store,values[:2048],values[2048:4096])
        outputs=q+k+values[4096:]
    rust=output/'normalized-qkv.rs'
    report=write_arm_store_output(rust,database,outputs,hardware_boundaries=True)
    text=rust.read_text();start=text.index('pub fn predict_all_logits');begin=text.index('{',start)
    body=text[begin+1:text.rfind('}')]
    report.update(wholeModelAdmitted=False,scope='Full one-position convolution/QK component, owner must close projection inputs',coefficientsSha256=provenance['weightsSha256'])
    return body,report

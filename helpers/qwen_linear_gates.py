"""Build-time complete all-head gates, bind A/B projections inside owner."""
import hashlib,json,struct
from pathlib import Path
from qwen_arm_store_output import write_arm_store_output
from qwen_compile_store import CompileStore
from qwen_embedded_math import emit as emit_gpu
from qwen_self_contained_run import timed
from qwen_stream_projection import GlobalProducers,literal


def emit(reader,exp_binary,exp_archive,output,*,layer=0):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    prefix=f'language_model.model.layers.{layer}.linear_attn.'
    if any(reader.tensors[prefix+name][2]['shape']!=[48] for name in ('A_log','dt_bias')):raise ValueError('All48 gate coefficient coordinates required')
    words=[reader.stored(prefix+'A_log',i) for i in range(48)]
    encoded=b''.join(struct.pack('<I',word<<16) for word in words)
    raw,metrics=timed([str(Path(exp_binary).resolve())],data=encoded,stderr_path=output/'coefficient.log',timeout=180)
    if len(raw)!=48*4:raise ValueError('Complete real A_log coefficients required')
    coefficients=struct.unpack('<48f',raw);biases=[reader.stored(prefix+'dt_bias',i) for i in range(48)]
    inputs=tuple(f'X{i+1}' for i in range(96));database=output/'compiler.sqlite'
    provenance={'dtype':'BF16','aLogWords':words,'dtBiasWords':biases,'derivedExpWords':list(struct.unpack('<48I',raw)),
        'generatorSha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with CompileStore(database,inputs,provenance) as store:
        builder=GlobalProducers(store,());products=[];beta=[]
        with store.db:
            for h in range(48):
                shifted=builder.operation('RBF16(X999999900)',builder.add(inputs[h],literal(biases[h])))
                soft=builder.operation('SoftplusBF16(X999999900)',shifted)
                products.append(builder.multiply(repr(-coefficients[h]),soft))
                beta.append(builder.operation('SigmoidBF16(X999999900)',inputs[48+h]))
        outputs=tuple(products+beta)
    rust=output/'gates.rs';report=write_arm_store_output(rust,database,outputs)
    text=rust.read_text();begin=text.index('{',text.index('pub fn predict_all_logits'))
    cpu=text[begin+1:text.rfind('}')]
    decl,gpu,gpu_report=emit_gpu(exp_archive,'qwen_archive_exp',48,48,48,1)
    report.update(scope='All48 gate heads from component A/B inputs, owner closes projection dependencies',wholeModelAdmitted=False,
        coefficientDerivation=metrics,derivedCoefficientWords=provenance['derivedExpWords'],exp=gpu_report)
    return cpu,decl,gpu,report

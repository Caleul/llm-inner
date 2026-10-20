"""Compose all real A/B heads through Softplus/beta from original embeddings.

The final F32 exponential decay is not yet emitted by this prefix stage.
All Q4 rows, coefficients and original RMS dependencies are preserved.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_compile_store import CompileStore
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_stream_projection import project,GlobalProducers,literal


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path);parser.add_argument('input_program',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    raw=args.input_program.read_bytes();data=json.loads(raw)
    program=ScalarProgram(tuple(data['inputs']),tuple(map(tuple,data['definitions'])),tuple(data['outputs'])).validate()
    provenance={'checkpointConfigSha256':hashlib.sha256((args.checkpoint/'config.json').read_bytes()).hexdigest(),
        'inputProgramSha256':hashlib.sha256(raw).hexdigest(),'dtype':'BF16','generatedSequenceLength':1}
    with CompileStore(args.output/'compiler.sqlite',program.inputs,provenance) as store,QwenQ4Checkpoint(args.checkpoint) as reader:
        inputs=store.append('original-input-rms-closure',program)
        prefix='language_model.model.layers.0.linear_attn.'
        def progress(row):print(json.dumps(row),flush=True)
        a,ac=project(store,reader,prefix+'in_proj_a.weight',inputs,bf16_inputs=True,progress=progress)
        b,bc=project(store,reader,prefix+'in_proj_b.weight',inputs,bf16_inputs=True,progress=progress)
        if len(a)!=len(b) or len(a)!=48:raise ValueError('Complete 48-head gate geometry required')
        builder=GlobalProducers(store,());soft=[];beta=[]
        with store.db:
            for head in range(48):
                bias=literal(reader.stored(prefix+'dt_bias',head))
                shifted=builder.operation('RBF16(X999999900)',builder.add(a[head],bias))
                soft.append(builder.operation('SoftplusBF16(X999999900)',shifted))
                beta.append(builder.operation('SigmoidBF16(X999999900)',b[head]))
        outputs=tuple(soft+beta)
        (args.output/'bindings.json').write_text(json.dumps({'inputs':store.inputs,'outputs':outputs})+'\n')
        report={'scope':'First-layer all48 A/B projection heads, Softplus and beta; final exponential decay not included',
            'wholeModelAdmitted':False,'inputCoordinates':len(store.inputs),'outputCoordinates':len(outputs),
            'inputOnlyDependencyClosure':True,'aProjection':ac,'bProjection':bc,'seconds':time.monotonic()-started}
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()

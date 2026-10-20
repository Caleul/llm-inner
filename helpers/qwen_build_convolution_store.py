"""Compose depthwise causal convolution with its complete input closure.

The supplied descriptor must contain every QKV channel for every chronological
position. Its original inputs are retained; no intermediate activation is
introduced as a runtime input. This builds a dependency stage, not final logits.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_compile_store import CompileStore
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_causal_convolution import convolution
from qwen_stream_store_export import export_closure


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path);parser.add_argument('input_program',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--sequence-length',type=int,required=True)
    parser.add_argument('--tensor',default='language_model.model.layers.0.linear_attn.conv1d.weight')
    args=parser.parse_args()
    if not 1<=args.sequence_length<=262144:raise ValueError('Invalid sequence length')
    args.output.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    raw=args.input_program.read_bytes();data=json.loads(raw)
    program=ScalarProgram(tuple(data['inputs']),tuple(map(tuple,data['definitions'])),tuple(data['outputs'])).validate()
    provenance={'checkpointConfigSha256':hashlib.sha256((args.checkpoint/'config.json').read_bytes()).hexdigest(),
        'inputProgramSha256':hashlib.sha256(raw).hexdigest(),'dtype':'BF16','sequenceLength':args.sequence_length}
    with QwenQ4Checkpoint(args.checkpoint) as reader:
        channels=reader.tensors[args.tensor][2]['shape'][0]
        if len(program.outputs)!=args.sequence_length*channels:raise ValueError('Missing full chronological QKV channel closure')
        with CompileStore(args.output/'compiler.sqlite',program.inputs,provenance) as store:
            bound=store.append('complete-input-closure',program)
            sequence=tuple(bound[i*channels:(i+1)*channels] for i in range(args.sequence_length))
            result=convolution(store,reader,args.tensor,sequence)
            outputs=tuple(value for position in result for value in position)
            report=export_closure(args.output/'compiler.sqlite',outputs,args.output/'program.json')
    report.update(inputCoordinates=len(program.inputs),outputCoordinates=len(outputs),sequenceLength=args.sequence_length,
        scope='QKV plus causal convolution dependency closure, not final logits',seconds=time.monotonic()-started,
        inputOnlyDependencyClosure=True,wholeModelAdmitted=False,provenance=provenance)
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()

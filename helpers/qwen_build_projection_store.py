"""Generate every row of a real Qwen projection in resumable compiler state.

This builds one genuine model dependency stage, not a whole-model artifact.
The numerical schedule is the one-position QMV schedule. Matrix selection
and any explicit row subset are reported; no inference domain is narrowed.
"""
import argparse
import hashlib
import json
import resource
import shutil
import time
from pathlib import Path
from direct_sympy_scalar import ScalarProgram
from qwen_compile_store import CompileStore
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_stream_projection import project
from qwen_stream_store_export import export_closure


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        while data:=stream.read(1024*1024):value.update(data)
    return value.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('input_program',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--tensor',default='language_model.model.layers.0.linear_attn.in_proj_qkv.weight')
    parser.add_argument('--rows',type=int,nargs='+')
    parser.add_argument('--export',action='store_true',help='Export the reachable compiler descriptor with bounded-memory disk traversal')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    raw=json.loads(args.input_program.read_text())
    program=ScalarProgram(tuple(raw['inputs']),tuple(map(tuple,raw['definitions'])),tuple(raw['outputs'])).validate()
    provenance={'checkpointConfigSha256':digest(args.checkpoint/'config.json'),
        'inputProgramSha256':digest(args.input_program),'dtype':'BF16',
        'checkpointContextDomain':[1,262144],'generatedSequenceLength':1,
        'schedule':'one-position QMV, not whole-context/model admission'}
    started=time.monotonic();report={'scope':'Complete selected projection stage from original embeddings; not all64 layers or final logits',
        'wholeModelAdmitted':False,'status':'running','provenance':provenance,'tensor':args.tensor}
    def save():
        report['seconds']=time.monotonic()-started
        report['peakRssBytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        (args.output/'progress.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    try:
        with CompileStore(args.output/'compiler.sqlite',program.inputs,provenance) as store,QwenQ4Checkpoint(args.checkpoint) as reader:
            normalized=store.append('input-producer-closure',program)
            def progress(row):
                report['projection']=row;save()
                print(json.dumps(row),flush=True)
                if shutil.disk_usage(args.output).free<8*1024**3:
                    raise RuntimeError('Build stopped at disk reserve; completed rows retained, no omitted row admitted')
            outputs,emission=project(store,reader,args.tensor,normalized,bf16_inputs=True,rows=args.rows,progress=progress)
            report.update(status='complete',emission=emission,outputProducers=outputs)
            if args.export:
                report['export']=export_closure(args.output/'compiler.sqlite',outputs,args.output/'program.json')
            save()
    except BaseException as error:
        report.update(status='failed',failure={'type':type(error).__name__,'message':str(error)})
        save();raise


if __name__=='__main__':main()

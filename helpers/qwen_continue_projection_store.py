"""Continue full QKV into causal convolution and Q/K normalization.

Reuses immutable compiler producers without loading the multi-million-node
projection descriptor into Python. Concurrent unfinished generation is rejected.
The checkpoint and every projection row are revalidated before composition.
"""
import argparse
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from qwen_compile_store import CompileStore
from qwen_q4_checkpoint import QwenQ4Checkpoint
from qwen_stream_projection import project
from qwen_causal_convolution import convolution
from qwen_qk_normalization import normalize
from qwen_stream_store_export import export_closure


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path);parser.add_argument('projection_store',type=Path)
    parser.add_argument('--export',action='store_true')
    args=parser.parse_args();directory=args.projection_store
    progress=json.loads((directory/'progress.json').read_text())
    if progress['status']!='complete' or not progress['emission']['allRows']:
        raise ValueError('Full projection generation must be complete before dependent composition')
    path=(directory/'compiler.sqlite').resolve()
    with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as db:
        metadata=json.loads(db.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])
        bindings=json.loads(db.execute("SELECT outputs FROM stages WHERE name='input-producer-closure'").fetchone()[0])
    provenance=metadata['provenance']
    if provenance.get('generatedSequenceLength')!=1:raise ValueError('This continuation requires a one-position QMV projection')
    if hashlib.sha256((args.checkpoint/'config.json').read_bytes()).hexdigest()!=provenance['checkpointConfigSha256']:
        raise ValueError('Checkpoint configuration provenance mismatch')
    tensor=progress['tensor'];suffix='.in_proj_qkv.weight'
    if not tensor.endswith(suffix):raise ValueError('Expected full linear-attention QKV projection')
    conv_tensor=tensor.removesuffix(suffix)+'.conv1d.weight';started=time.monotonic()
    with CompileStore(path,metadata['inputs'],provenance) as store,QwenQ4Checkpoint(args.checkpoint) as reader:
        qkv,emission=project(store,reader,tensor,bindings,bf16_inputs=True)
        if not emission['allRows']:raise ValueError('Incomplete QKV producer closure')
        convolved=convolution(store,reader,conv_tensor,(qkv,))[0]
        config=reader.config.get('text_config',reader.config)
        heads=config['linear_num_key_heads'];width=config['linear_key_head_dim'];key_size=heads*width
        q,k=normalize(store,convolved[:key_size],convolved[key_size:2*key_size],heads=heads,width=width)
        outputs=q+k+convolved[2*key_size:]
        (directory/'normalized-qkv-bindings.json').write_text(json.dumps({'inputs':store.inputs,'outputs':outputs})+'\n')
        (directory/'qkv-bindings.json').write_text(json.dumps({'inputs':store.inputs,'outputs':qkv})+'\n')
        report={'stage':'QKV projection, causal convolution and Q/K normalization','outputProducers':outputs,'channels':len(outputs),'inputCoordinates':len(store.inputs),
            'sequenceLength':1,'wholeModelAdmitted':False,'originalInputClosure':True,'seconds':time.monotonic()-started}
        if args.export:report['export']=export_closure(path,outputs,directory/'normalized-qkv-program.json')
    (directory/'normalized-qkv-result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()

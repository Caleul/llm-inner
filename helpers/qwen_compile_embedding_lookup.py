"""Build-time constant folding of native BF16 affine token embeddings.

The resulting lookup data is embedded in Rust; no checkpoint or dequantization
is used by the final text interface. Whole checkpoint/reference parity pending.
"""
import hashlib
import json
from pathlib import Path
import numpy as np


def bf16(values):
    words=np.asarray(values,dtype=np.float32).view(np.uint32)
    nan=(words&np.uint32(0x7fffffff))>np.uint32(0x7f800000)
    rounded=(words+np.uint32(0x7fff)+((words>>16)&1))>>16
    rounded=np.where(nan,(words>>16)|np.uint32(0x40),rounded)
    return rounded.astype('<u2')


def fold_row(packed,scales,biases,width):
    if width%64 or len(packed)!=width//8 or len(scales)!=width//64 or len(biases)!=width//64:raise ValueError('Complete group64 embedding row required')
    packed=np.asarray(packed,dtype=np.uint32)
    indices=((packed[:,None]>>np.arange(0,32,4,dtype=np.uint32))&15).reshape(width).astype(np.float32)
    scale=(np.asarray(scales,dtype=np.uint16).astype(np.uint32)<<16).view(np.float32).repeat(64)
    bias=(np.asarray(biases,dtype=np.uint16).astype(np.uint32)<<16).view(np.float32).repeat(64)
    # Native expression types are BF16, including the multiplication result.
    product=(bf16(scale*indices).astype(np.uint32)<<16).view(np.float32)
    return bf16(product+bias)


def rust_source(path,*,rows,width):
    if type(rows) is not int or rows<1 or type(width) is not int or width<1:raise ValueError('Actual embedding geometry required')
    name=json.dumps(str(Path(path).resolve()))
    return f'''\nstatic EMBEDDING_WORDS:&[u8]=include_bytes!({name});
fn lookup_embeddings(tokens:&[u32])->Result<Vec<f32>,String>{{
    if tokens.is_empty()||tokens.len()>=EXCLUSIVE_CONTEXT_LIMIT{{return Err("Entrada fora do contexto compilado".to_owned())}}
    let mut result=Vec::with_capacity(tokens.len().checked_mul({width}).ok_or("Contexto excede enderecamento")?);
    for &token in tokens{{
        if token as usize>={rows}{{return Err("Token fora do vocabulario compilado".to_owned())}}
        let start=token as usize*{width*2};
        for pair in EMBEDDING_WORDS[start..start+{width*2}].chunks_exact(2){{result.push(f32::from_bits((u16::from_le_bytes([pair[0],pair[1]]) as u32)<<16));}}
    }}
    Ok(result)
}}
'''


def build(checkpoint,directory,*,progress=None):
    """Stream all token rows; preserve and verify any previous bytes on resume."""
    import sqlite3
    import os
    from qwen_q4_checkpoint import QwenQ4Checkpoint
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/'compiled-embeddings.bf16'
    database=directory/'embedding-compiler.sqlite'
    if path.exists() and not database.exists():raise ValueError('Existing unverified embedding data preserved')
    with QwenQ4Checkpoint(checkpoint) as reader:
        config=reader.config['text_config'];rows=config['vocab_size'];width=config['hidden_size']
        name='language_model.model.embed_tokens.weight';prefix=name.removesuffix('.weight')
        identity=hashlib.sha256(Path(__file__).read_bytes())
        for tensor,dtype,shape in ((name,'U32',[rows,width//8]),(prefix+'.scales','BF16',[rows,width//64]),(prefix+'.biases','BF16',[rows,width//64])):
            data,start,info=reader.tensors[tensor]
            if info['dtype']!=dtype or info['shape']!=shape:raise ValueError('Actual complete embedding tensor geometry required')
            identity.update(tensor.encode());count=(4 if dtype=='U32' else 2)*shape[0]*shape[1]
            for offset in range(0,count,8*1024*1024):identity.update(data[start+offset:start+min(count,offset+8*1024*1024)])
        signature=identity.hexdigest()
        db=sqlite3.connect(database)
        try:
            db.execute('CREATE TABLE IF NOT EXISTS identity(value TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS chunks(first_row INTEGER PRIMARY KEY,row_count INTEGER NOT NULL,sha256 TEXT NOT NULL)')
            old=db.execute('SELECT value FROM identity').fetchall()
            if old and old!=[(signature,)]:raise ValueError('Embedding compiler provenance changed; previous state preserved')
            if not old:db.execute('INSERT INTO identity VALUES (?)',(signature,));db.commit()
            completed=0
            if path.exists():
                with path.open('rb') as stream:
                    for first,count,digest in db.execute('SELECT first_row,row_count,sha256 FROM chunks ORDER BY first_row'):
                        if first!=completed or not 1<=count<=64:raise ValueError('Noncontiguous embedding resume state')
                        block=stream.read(count*width*2)
                        if len(block)!=count*width*2 or hashlib.sha256(block).hexdigest()!=digest:raise ValueError('Existing compiled embedding bytes changed')
                        completed+=count
            elif db.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]:raise ValueError('Committed embedding bytes absent')
            mode='r+b' if path.exists() else 'w+b'
            with path.open(mode) as stream:
                for first in range(completed,rows,64):
                    count=min(64,rows-first);block=bytearray()
                    for row in range(first,first+count):
                        values=[]
                        for tensor,dtype,size in ((name,'<u4',width//8),(prefix+'.scales','<u2',width//64),(prefix+'.biases','<u2',width//64)):
                            data,start,_=reader.tensors[tensor];item=np.dtype(dtype).itemsize
                            values.append(np.frombuffer(data,dtype=dtype,count=size,offset=start+row*size*item).copy())
                        block.extend(fold_row(*values,width).tobytes())
                    offset=first*width*2;stream.seek(offset);previous=stream.read(len(block))
                    if previous!=block[:len(previous)]:raise ValueError('Uncommitted embedding tail differs; preserved')
                    stream.seek(offset+len(previous));stream.write(block[len(previous):]);stream.flush();os.fsync(stream.fileno())
                    with db:db.execute('INSERT INTO chunks VALUES (?,?,?)',(first,count,hashlib.sha256(block).hexdigest()))
                    if progress:progress({'completedEmbeddingRows':first+count,'requestedEmbeddingRows':rows})
            if path.stat().st_size!=rows*width*2:raise ValueError('Unexpected embedding data extent; preserved')
        finally:db.close()
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    report={'completeEmbeddingTableGenerated':True,'rows':rows,'width':width,'bytes':path.stat().st_size,'sha256':digest.hexdigest(),'compilerIdentity':signature,'numericOrder':'BF16 multiply then BF16 add','embeddingReferenceParity':False,'wholeModelParity':False}
    (directory/'embedding-compiler-report.json').write_text(json.dumps(report,indent=2)+'\n')
    return rust_source(path,rows=rows,width=width),report

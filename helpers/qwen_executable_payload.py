"""Compile-time constant leaves stored in the owning executable's tail.

Darwin's ordinary linker truncates a >4GiB coefficient segment. These leaves
remain in the same executable, mapped read-only through the fixed OS ABI.
Only immutable weight storage is cached; activations never enter this mapping.
"""
import hashlib,json,re
from pathlib import Path

PAGE=16384


def incorporated_files(text):
    """Pin compile-time native math and archives, never runtime model files."""
    paths=set(re.findall(r'\.incbin \\"([^"\\]+)\\"',text))
    for literal in re.findall(r'include_bytes!\(("(?:[^"\\]|\\.)*")\)',text):paths.add(json.loads(literal))
    report=[]
    for name in sorted(paths):
        path=Path(name);checksum=hashlib.sha256()
        with path.open('rb') as stream:
            while block:=stream.read(1024*1024):checksum.update(block)
        report.append({'path':str(path.resolve()),'bytes':path.stat().st_size,'sha256':checksum.hexdigest()})
    return report


def layout(manifest):
    records=[];offset=0
    for item in manifest['leaves']:
        assembly=Path(item['object']).with_suffix('.s').read_text()
        match=re.search(r'^\.incbin (".*")$',assembly,re.M)
        if match is None:raise ValueError('Missing defined constant producer')
        path=Path(json.loads(match[1]));size=item['bytes']
        if path.stat().st_size!=size:raise ValueError('Constant size changed')
        records.append(dict(item,path=str(path),payloadOffset=offset))
        offset=(offset+size+PAGE-1)//PAGE*PAGE
    return records,offset


def incorporate(text,records,size,*,entry_function='predict_prefix',scalar_output=False,input_dtype='f64'):
    prefix='''
let executable_payload=std::sync::OnceLock::<usize>::new();
static OWN_CONSTANT_PAYLOAD:std::sync::OnceLock<usize>=std::sync::OnceLock::new();
let own_payload=*OWN_CONSTANT_PAYLOAD.get_or_init(||{
let own_path=std::env::current_exe().expect("Owning executable path");
let file=std::fs::File::open(own_path).expect("Owning executable constants");
let file_size=file.metadata().expect("Owning executable size").len() as usize;
assert!(file_size>=PAYLOAD_SIZE);
let offset=file_size-PAYLOAD_SIZE;assert_eq!(offset%16384,0);
let mapped=unsafe{qwen_payload_mmap(std::ptr::null_mut(),PAYLOAD_SIZE,1,2,std::os::fd::AsRawFd::as_raw_fd(&file),offset as i64)};
assert_ne!(mapped as usize,usize::MAX);mapped as usize
});
'''.replace('PAYLOAD_SIZE',str(size)).replace('let executable_payload=std::sync::OnceLock::<usize>::new();\n','')
    addresses={item['pointerSymbol']:item['payloadOffset'] for item in records}
    if len(addresses)!=len(records):raise ValueError('Duplicate native coefficient address')
    pattern=re.compile(r'let (coeff[123]_bytes):\*const u8;std::arch::asm!\("adrp \{ptr\},_(qwenptr_[A-Za-z_0-9]+)@PAGE","ldr \{ptr\},\[\{ptr\},_\2@PAGEOFF\]",ptr=out\(reg\) \1,options\(nostack,readonly,preserves_flags\)\);')
    def replace_address(match):
        if match[2] not in addresses:raise ValueError('Unknown native coefficient address')
        return f'let {match[1]}=(own_payload+{addresses[match[2]]}) as *const u8;'
    text,count=pattern.subn(replace_address,text)
    if '_qwenptr_' in text:raise ValueError('Unresolved native coefficient address')
    if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*',entry_function):raise ValueError('Invalid owning entry symbol')
    if input_dtype not in ('f32','f64'):raise ValueError('Supported embedding scalar type required')
    return_type='f32' if scalar_output else 'Vec<f32>'
    marker=f'pub fn {entry_function}(input:&[{input_dtype}])->{return_type}'+'{'
    if text.count(marker)!=1:raise ValueError('Exactly one owning inference function required')
    text=text.replace(marker,marker+prefix)
    declaration='unsafe extern "C"{#[link_name="mmap"]fn qwen_payload_mmap(a:*mut std::ffi::c_void,n:usize,p:i32,f:i32,fd:i32,o:i64)->*mut std::ffi::c_void;}\n'
    text=text.replace('#[inline(never)]\n'+marker,declaration+'#[inline(never)]\n'+marker)
    if declaration not in text:text=text.replace(marker,declaration+marker)
    # The I/O harness can sit more than128MiB beyond the owning math atom.
    # An indirect call avoids a Mach-O branch island that cannot be inserted
    # into the middle of that atom. The inference body itself is unchanged.
    text=text.replace(f'let output={entry_function}(&input);',f'let predict=std::hint::black_box({entry_function} as fn(&[{input_dtype}])->{return_type});let output=predict(&input);')
    return text,count


def append(binary,records,size):
    binary=Path(binary);start=(binary.stat().st_size+PAGE-1)//PAGE*PAGE
    with binary.open('r+b') as output:
        output.truncate(start+size)
        for item in records:
            output.seek(start+item['payloadOffset']);checksum=hashlib.sha256();written=0
            with Path(item['path']).open('rb') as source:
                while block:=source.read(1024*1024):
                    checksum.update(block);output.write(block);written+=len(block)
            if written!=item['bytes'] or checksum.hexdigest()!=item['sourceSha256']:
                raise ValueError('Constant producer changed; executable not admitted')
    return {'payloadFileOffset':start,'payloadBytes':size,'binaryBytes':binary.stat().st_size,
            'storage':'Read-only mapping of immutable constants in the owning executable',
            'checkpointReadAtRuntime':False,'externalModelFileRequired':False,
            'persistentActivationCache':False,'leaves':len(records)}


def reuse_payload(binary,records,size,base,*,sparse_padding=False):
    """Clone immutable executable extents, then replace only its code prefix.

    APFS copy-on-write keeps each output a complete independent file. No
    runtime dependency on the base executable or another artifact is created.
    """
    import ctypes,os,tempfile
    binary=Path(binary);base=Path(base)
    meta=json.loads((base.parent/'emission.json').read_text())['ownExecutablePayload']
    offset=meta['payloadFileOffset'];before=base.stat()
    if meta['payloadBytes']!=size or before.st_size!=offset+size or offset%PAGE:
        raise ValueError('Reusable executable payload layout is incompatible')
    if binary.stat().st_size>offset:
        raise ValueError('New code prefix exceeds reusable payload capacity')
    with base.open('rb') as stream:
        for item in records:
            stream.seek(offset+item['payloadOffset']);checksum=hashlib.sha256();remaining=item['bytes']
            while remaining:
                block=stream.read(min(1024*1024,remaining))
                if not block:raise ValueError('Truncated reusable executable constants')
                checksum.update(block);remaining-=len(block)
            if checksum.hexdigest()!=item['sourceSha256']:
                raise ValueError('Reusable executable constant producer differs')
    fingerprint=(before.st_ino,before.st_size,before.st_mtime_ns)
    code_bytes=binary.stat().st_size
    with tempfile.TemporaryDirectory(dir=binary.parent) as scratch:
        clone=Path(scratch)/'independent-executable'
        library=ctypes.CDLL(None,use_errno=True)
        library.clonefile.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.c_int]
        library.clonefile.restype=ctypes.c_int
        if library.clonefile(os.fsencode(base.resolve()),os.fsencode(clone.resolve()),0):
            error=ctypes.get_errno();raise OSError(error,os.strerror(error))
        after=base.stat()
        if (after.st_ino,after.st_size,after.st_mtime_ns)!=fingerprint:
            raise ValueError('Reusable executable changed while cloning')
        with clone.open('r+b') as output,binary.open('rb') as code:
            while block:=code.read(1024*1024):output.write(block)
            remaining=offset-code_bytes
            if sparse_padding:
                # Only the NEW clone is modified. Existing artifacts remain intact.
                aligned=(code_bytes+PAGE-1)//PAGE*PAGE
                output.write(bytes(aligned-code_bytes));output.flush()
                if aligned<offset:
                    class Punch(ctypes.Structure):
                        _fields_=[('flags',ctypes.c_uint),('reserved',ctypes.c_uint),('offset',ctypes.c_int64),('length',ctypes.c_int64)]
                    import fcntl
                    fcntl.fcntl(output.fileno(),99,bytes(Punch(0,0,aligned,offset-aligned)))
            else:
                while remaining:
                    chunk=min(1024*1024,remaining);output.write(bytes(chunk));remaining-=chunk
        os.replace(clone,binary)
    return {'payloadFileOffset':offset,'payloadBytes':size,'binaryBytes':binary.stat().st_size,
            'storage':'Immutable constants in an independent copy-on-write clone of the owning executable',
            'checkpointReadAtRuntime':False,'externalModelFileRequired':False,
            'persistentActivationCache':False,'leaves':len(records),'copyOnWriteClone':True,
            'runtimeBaseExecutableRequired':False,'newCodePrefixBytes':code_bytes,'sparseCodePadding':sparse_padding}


def main():
    import argparse
    from qwen_self_contained_run import timed
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--wrap-pages',action='store_true')
    p.add_argument('--measure-forwards',action='store_true',help='Report each inference duration on stderr; preserve the binary output protocol')
    p.add_argument('--measure-metal-memory',action='store_true',help='Sample Metal allocated resources after each forward, outside inference timing')
    p.add_argument('--reuse-payload-from',type=Path,help='Clone a verified compatible executable payload instead of writing another physical weight copy')
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((args.source/'emission.json').read_text());raw=(args.source/'prefix.rs').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=metadata['sourceSha256']:raise ValueError('Owning source changed')
    records,size=layout(metadata['nativeConstants']);text,count=incorporate(raw.decode(),records,size,entry_function=metadata.get('entryFunction','predict_prefix'),scalar_output=metadata.get('scalarOutput',False))
    if args.wrap_pages:
        marker='#[link_name="objc_msgSend"] fn send_bytes'
        text=text.replace(marker,'#[link_name="objc_msgSend"] fn send_no_copy(receiver:Id,selector:Id,pointer:*mut c_void,length:usize,options:usize,deallocator:Id)->Id;\n'+marker,1)
        pattern=re.compile(r'let (coeff[123])=send_bytes\(device,sel\("newBufferWithBytes:length:options:"\),(coeff[123]_bytes) as \*const c_void,(\d+),0\);')
        def wrap(match):
            name,pointer,length=match[1],match[2],int(match[3])
            copy=f'send_bytes(device,sel("newBufferWithBytes:length:options:"),{pointer} as *const c_void,{length},0)'
            return f'let {name}={{let buffer=send_no_copy(device,sel("newBufferWithBytesNoCopy:length:options:deallocator:"),{pointer} as *mut c_void,{(length+PAGE-1)//PAGE*PAGE},0,std::ptr::null_mut());if buffer.is_null(){{{copy}}}else{{buffer}}}};'
        text,wrapped=pattern.subn(wrap,text)
        if wrapped!=count:raise ValueError('Complete coefficient page ownership required')
    if args.measure_forwards:
        call='let output=predict(&input);'
        if text.count(call)!=1:raise ValueError('Exactly one harness inference call required for timing')
        text=text.replace(call,'let forward_start=std::time::Instant::now();'+call+'let forward_seconds=forward_start.elapsed().as_secs_f64();eprintln!("{{\\\"forwardSeconds\\\":{}}}",forward_seconds);')
    if args.measure_metal_memory:
        if 'fn MTLCreateSystemDefaultDevice()->Id;' not in text or 'fn send_status(receiver:Id,selector:Id)->usize;' not in text:
            raise ValueError('Metal resource sampling requires the existing typed system ABI')
        marker='let mut out=Vec::new();'
        if text.count(marker)!=1:raise ValueError('Exactly one harness output serialization site required for resource sampling')
        # This is harness instrumentation. It never feeds inference or changes
        # input/output values, and it retains no device or activation state.
        text=text.replace(marker,'let metal_allocated_bytes=unsafe{let device=MTLCreateSystemDefaultDevice();let bytes=send_status(device,sel("currentAllocatedSize"));send0(device,sel("release"));bytes};eprintln!("{{\\\"metalAllocatedBytes\\\":{}}}",metal_allocated_bytes);'+marker)
    rust=args.output/'prefix.rs';rust.write_text(text)
    pinned_files=incorporated_files(text)
    metadata.update(sourceSha256=hashlib.sha256(text.encode()).hexdigest(),status='emitted',wholeModelAdmitted=False,immutableConstantAddresses=count,wrapCoefficientPages=args.wrap_pages,measureForwards=args.measure_forwards,measureMetalMemory=args.measure_metal_memory,incorporatedCompileTimeFiles=pinned_files)
    report=args.output/'emission.json';report.write_text(json.dumps(metadata,indent=2)+'\n')
    try:
        _,metrics=timed(['rustc','--edition=2021','--cap-lints','allow','-C','panic=abort','-C','code-model=large',str(rust),'-o',str(args.output/'prefix')],stderr_path=args.output/'compile.log',timeout=1800)
        if incorporated_files(text)!=pinned_files:raise ValueError('Incorporated numerical code changed during compilation; binary not admitted')
        payload=reuse_payload(args.output/'prefix',records,size,args.reuse_payload_from) if args.reuse_payload_from else append(args.output/'prefix',records,size)
        metadata.update(compile=metrics,ownExecutablePayload=payload,status='compiled')
    except Exception as error:
        metadata.update(status='compilation failed',error=str(error),compile=getattr(error,'metrics',None));raise
    finally:report.write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'compile':metadata['compile'],'payload':metadata['ownExecutablePayload']}))


if __name__=='__main__':main()

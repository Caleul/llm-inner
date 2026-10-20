"""Transport compiler assembly through a bounded FIFO into a lossless archive."""
import gzip
import hashlib
import os
import re
import stat
import subprocess
import threading
from pathlib import Path


def discover_intermediate(command, source, binary, probe_folder):
    """Ask this compiler for its single-CGU name without compiling the model."""
    if '-Ccodegen-units=1' not in command:
        raise ValueError('One codegen unit is required for assembly streaming')
    probe_folder = Path(probe_folder)
    probe_folder.mkdir(parents=True, exist_ok=True)
    probe_source = probe_folder / Path(source).name
    probe_source.write_text('fn main(){}\n')
    probe_ir = probe_source.with_suffix('.ll')
    args = ['--emit=llvm-ir' if v == '--emit=asm,link' else
            str(probe_source) if v == str(source) else
            str(probe_ir) if v == str(binary) else v for v in command]
    subprocess.run(args, check=True, capture_output=True, timeout=30)
    text = probe_ir.read_text()
    match = re.search(r'^source_filename = "([^"]+)"', text, re.M)
    if match is None or not match[1].endswith('-cgu.0'):
        raise ValueError('Compiler did not expose one complete codegen unit')
    intermediate = Path(binary).with_name(Path(binary).name + '.' + match[1] + '.rcgu.s')
    return intermediate, {'module':match[1], 'probeIrSha256':hashlib.sha256(text.encode()).hexdigest(),
                          'compilerVersion':subprocess.check_output([command[0],'-Vv'],text=True)}


def compile_stream(command, archive, run, *, intermediate=None):
    archive = Path(archive)
    fifo = Path(intermediate) if intermediate is not None else archive.with_name(archive.name + '.compiler-fifo')
    os.mkfifo(fifo)
    keeper = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
    keeper_lock = threading.Lock()
    state = {}

    def close_keeper():
        nonlocal keeper
        with keeper_lock:
            if keeper is not None:
                os.close(keeper)
                keeper = None

    def consume():
        checksum = hashlib.sha256()
        count = 0
        try:
            with open(fifo, 'rb') as source, gzip.open(archive, 'wb', compresslevel=1) as target:
                while chunk := source.read1(1024 * 1024):
                    if intermediate is not None and count == 0:
                        for candidate in fifo.parent.glob('*.rcgu.s'):
                            if candidate != fifo and stat.S_ISREG(candidate.stat().st_mode):
                                raise ValueError('Compiler used an unexpected regular assembly intermediate: '+str(candidate))
                        # LLVM already opened the FIFO. Its file descriptor
                        # keeps streaming after this path replacement. Rust's
                        # later copy sees an empty regular transport stub;
                        # the complete real assembly is retained in archive.
                        stub = fifo.with_name(fifo.name + '.transport-stub')
                        stub.write_bytes(b'')
                        os.replace(stub, fifo)
                        close_keeper()
                        state['finalAssemblyCopyStubbed'] = True
                    target.write(chunk)
                    checksum.update(chunk)
                    count += len(chunk)
            state.update(uncompressedBytes=count, uncompressedSha256=checksum.hexdigest())
        except BaseException as error:
            state['error'] = error
            # Release the last reader too: compiler writes then fail instead
            # of waiting forever after a consumer/storage failure.
            close_keeper()

    worker = threading.Thread(target=consume, daemon=True)
    worker.start()
    patched = []
    changes = 0
    for argument in command:
        if argument == '--emit=asm,link':
            # Preserve the compiler's spelling: canonicalizing a symlink or
            # relative path makes rustc try to copy the FIFO onto itself.
            argument = '--emit=asm=' + str(fifo) + ',link'
            changes += 1
        patched.append(argument)
    failure = None
    result = None
    try:
        if changes != 1:
            raise ValueError('One explicit assembly/link emission is required')
        result = run(patched)
    except BaseException as error:
        failure = error
    finally:
        close_keeper()
        worker.join(timeout=60)
        fifo.unlink(missing_ok=True)
    if worker.is_alive():
        raise TimeoutError('Assembly archive consumer did not finish')
    if 'error' in state:
        if failure is not None:
            failure.assemblyArchiveFailure = str(state['error'])
            raise failure from state['error']
        raise state['error']
    if failure is not None:
        raise failure
    if state.get('uncompressedBytes',0) == 0:
        raise ValueError('Compiler emitted no auditable assembly')
    state.update(container='gzip', archiveBytes=archive.stat().st_size,
                 compilerAssemblyChanged=False, bufferBytes=1024 * 1024,
                 intermediateAssemblyStreamed=intermediate is not None)
    return result, state

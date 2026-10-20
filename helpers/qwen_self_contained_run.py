"""Compile and independently replay input-only Qwen scalar function closures.

This runner does not promote a component descriptor to whole-model evidence.
Every emitted mathematical helper is incorporated into the output's own body.
"""
import argparse
import hashlib
import json
import re
import subprocess
import time
import resource
import platform
import os
import signal
import ctypes
import tempfile
from pathlib import Path
import numpy as np
from direct_sympy_scalar import ScalarProgram
from qwen_closed_output import write_closed_outputs


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024): h.update(block)
    return h.hexdigest()


class ProcessUsage(ctypes.Structure):
    _fields_ = [('uuid', ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64)
        for name in ('user', 'system', 'idle', 'interrupt', 'pageins', 'wired',
                     'resident', 'footprint', 'start', 'exit')]


def group_footprint(group):
    if platform.system() != 'Darwin': return 0
    library = ctypes.CDLL('/usr/lib/libproc.dylib')
    total = 0
    rows = subprocess.check_output(['ps', '-axo', 'pid,pgid'], text=True)
    for row in rows.splitlines()[1:]:
        pid, pgid = map(int, row.split())
        if pgid == group:
            usage = ProcessUsage()
            if library.proc_pid_rusage(pid, 0, ctypes.byref(usage)) == 0:
                total += usage.footprint
    return total


def timed(command, *, data=None, stderr_path=None, timeout=900,
          footprint_limit=20 * 1024**3):
    started = time.monotonic()
    peak = 0
    input_stream=tempfile.TemporaryFile()
    if data is not None:input_stream.write(data)
    input_stream.seek(0)
    process = subprocess.Popen(['/usr/bin/time', '-l', *command], stdin=input_stream,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    failure = None
    pending = None
    while True:
        try:
            stdout, stderr_bytes = process.communicate(pending, timeout=0.25)
            break
        except subprocess.TimeoutExpired:
            pending = None
            peak = max(peak, group_footprint(process.pid))
            if peak > footprint_limit:
                failure = MemoryError(f'Compiler process group footprint {peak} exceeds {footprint_limit} bytes')
            elif time.monotonic() - started > timeout:
                failure = TimeoutError('Command and its child processes stopped after deadline')
            if failure is not None:
                os.killpg(process.pid, signal.SIGTERM)
                try: stdout, stderr_bytes = process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    stdout, stderr_bytes = process.communicate()
                break
    input_stream.close()
    stderr = stderr_bytes.decode(errors='replace')
    if stderr_path is not None: stderr_path.write_text(stderr)
    cpu_time = re.search(r'([0-9.]+)\s+real\s+([0-9.]+)\s+user\s+([0-9.]+)\s+sys',stderr)
    maximum = re.search(r'(\d+)\s+maximum resident set size', stderr)
    footprint = re.search(r'(\d+)\s+peak memory footprint', stderr)
    metrics = {'wallSeconds':time.monotonic()-started,
               'peakRssBytes':int(maximum[1]) if maximum else None,
               'cpuUserSeconds':float(cpu_time[2]) if cpu_time else None,
               'cpuSystemSeconds':float(cpu_time[3]) if cpu_time else None,
               'peakMemoryFootprintBytes':max(peak, int(footprint[1]) if footprint else 0),
               'footprintLimitBytes':footprint_limit, 'exitCode':process.returncode}
    if failure is None and process.returncode:
        failure = RuntimeError(f'Execution failed ({process.returncode}): {stderr[:1200]}')
    if failure is not None:
        failure.metrics = metrics
        raise failure
    return stdout, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('program', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--store-database',type=Path,help='Emit directly from immutable compiler state; PROGRAM supplies only original inputs and output bindings')
    parser.add_argument('--outputs', type=int, nargs='+', help='Explicit component coordinates; never whole-model admission')
    parser.add_argument('--opt-level', choices=['0','1','2','3'], default='0')
    parser.add_argument('--compile-seconds', type=int, default=900)
    parser.add_argument('--fragment-math', action='store_true')
    parser.add_argument('--code-blob', action='store_true')
    parser.add_argument('--hardware-boundaries', action='store_true')
    parser.add_argument('--arm', action='store_true', help='Embedded Apple ARM64 arithmetic, no runtime helper calls')
    parser.add_argument('--fixed-local-storage', action='store_true')
    parser.add_argument('--joint', action='store_true')
    parser.add_argument('--branchless-rounding', action='store_true')
    args = parser.parse_args()
    if (args.hardware_boundaries or args.code_blob) and not args.arm:
        parser.error('--hardware-boundaries and --code-blob require --arm')
    if args.store_database and not (args.arm and args.joint and args.code_blob):
        parser.error('--store-database requires --arm --joint --code-blob')
    args.output.mkdir(parents=True,exist_ok=True)
    report = {'scope':'Supplied scalar descriptor and reference corpus only; not complete Qwen',
              'wholeModelAdmitted':False, 'programSha256':digest(args.program),
              'referenceSha256':digest(args.reference), 'optLevel':int(args.opt_level)}
    report['platform']={'system':platform.system(),'machine':platform.machine(),
                        'cpuCount':os.cpu_count(),
                        'rustc':subprocess.check_output(['rustc','--version'],text=True).strip()}
    def save(): (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    data = json.loads(args.program.read_text())
    coordinates=args.outputs if args.outputs is not None else list(range(len(data['outputs'])))
    if len(set(coordinates))!=len(coordinates) or any(i<0 or i>=len(data['outputs']) for i in coordinates):
        raise ValueError('Invalid component output selection')
    report['descriptorOutputCoordinates']=coordinates
    data['outputs']=[data['outputs'][i] for i in coordinates]
    program = ScalarProgram(tuple(data['inputs']),() if args.store_database else tuple(tuple(d) for d in data['definitions']),tuple(data['outputs']))
    if not args.store_database:program.validate()
    else:report['compilerStateSha256Before']=digest(args.store_database)
    source = args.output/'outputs.rs'
    started=time.monotonic()
    if args.arm:
        if platform.system()!='Darwin' or platform.machine()!='arm64':
            raise ValueError('This ARM candidate is supported only on Apple ARM64')
        if args.store_database:
            from qwen_arm_store_output import write_arm_store_output
            report['emission']=write_arm_store_output(source,args.store_database,program.outputs,hardware_boundaries=args.hardware_boundaries)
            if report['emission']['inputCoordinates']!=len(program.inputs):raise ValueError('Original input interface mismatch')
            import sqlite3
            with sqlite3.connect(args.store_database.resolve().as_uri()+'?mode=ro',uri=True) as db:
                metadata=json.loads(db.execute("SELECT value FROM metadata WHERE key='provenance'").fetchone()[0])
            if tuple(metadata['inputs'])!=program.inputs:raise ValueError('Original input names mismatch')
            report['compilerStateSha256After']=digest(args.store_database)
            if report['compilerStateSha256Before']!=report['compilerStateSha256After']:raise ValueError('Compiler state changed during emission')
        else:
            from qwen_arm_closed_output import write_arm_outputs
            report['emission']=write_arm_outputs(source,program,joint=args.joint,hardware_boundaries=args.hardware_boundaries,code_blob=args.code_blob)
    else:
        report['emission']=write_closed_outputs(source,program,incorporate_math=True,fragment_math=args.fragment_math,joint_outputs=args.joint,branchless_rounding=args.branchless_rounding,fixed_local_storage=args.fixed_local_storage)
    report['emissionSeconds']=time.monotonic()-started
    report['emissionPeakRssBytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform.system()=='Darwin' else 1024)
    report['sourceBytes']=source.stat().st_size
    report['outputFunctions']=report['emission']['outputFunctions']
    report['outputCoordinates']=len(program.outputs)
    report['inputCoordinates']=len(program.inputs)
    save()
    # IO loops belong only to the replay harness; every computational output
    # function above is standalone straight-line arithmetic and conditionals.
    with source.open('a') as out:
        out.write('use std::io::{Read,Write};fn main(){let mut b=Vec::new();std::io::stdin().read_to_end(&mut b).unwrap();')
        out.write(f'assert_eq!(b.len()%({len(program.inputs)}*4),0);')
        out.write(f'for row in b.chunks_exact({len(program.inputs)}*4){{let input:Vec<f64>=row.chunks_exact(4).map(|v|f32::from_le_bytes(v.try_into().unwrap()) as f64).collect();')
        if args.joint:
            out.write('let values=predict_all_logits(&input);let mut output=Vec::with_capacity(values.len()*8);')
            # Serialization is harness IO, not model execution. Keep this
            # bounded source instead of generating one Rust write call per
            # coordinate (248320 calls would dominate frontend compilation).
            out.write('for y in values{output.extend_from_slice(&y.to_le_bytes());}std::io::stdout().write_all(&output).unwrap();')
        else:
            for i in range(len(program.outputs)):
                out.write(f'let y=predict_logit{i}(&input);std::io::stdout().write_all(&y.to_le_bytes()).unwrap();')
        out.write('}}')
    report['sourceSha256']=digest(source)
    binary=args.output/'outputs'
    try:
        _,report['compile']=timed(['rustc','--edition=2021','--cap-lints','allow',
            '-C','opt-level='+args.opt_level,'-C','incremental='+str(args.output/'rust-incremental'),str(source),'-o',str(binary)],
            stderr_path=args.output/'compile.log',timeout=args.compile_seconds)
    except (RuntimeError,TimeoutError,MemoryError) as error:
        report['compile']=getattr(error,'metrics',{})
        report['failure']={'phase':'compile','type':type(error).__name__,'message':str(error)}
        save()
        raise
    report['binaryBytes']=binary.stat().st_size
    report['binarySha256']=digest(binary)
    save()
    reference=np.load(args.reference)
    inputs=reference['inputs' if 'inputs' in reference else 'inputF32']
    expected=(reference['expected'][:,coordinates].astype(np.uint32)<<16).view(np.float32).astype('<f8')
    actual,report['execute']=timed([str(binary.resolve())],data=inputs.astype('<f4').tobytes(),
        stderr_path=args.output/'execute.log',timeout=180)
    actual=np.frombuffer(actual,dtype='<f8').reshape(expected.shape)
    mask=actual.view(np.uint64)!=expected.view(np.uint64)
    report['comparisons']=int(mask.size)
    report['mismatches']=int(mask.sum())
    report['divergences']=[{'case':int(row),'output':int(col),'rustBits':int(actual.view(np.uint64)[row,col]),
        'referenceBits':int(expected.view(np.uint64)[row,col])} for row,col in np.argwhere(mask)[:20]]
    report['corpusParity']=not bool(mask.any())
    report['cases']=len(inputs)
    save()
    print(json.dumps(report),flush=True)
    return int(bool(mask.any()))


if __name__=='__main__':raise SystemExit(main())

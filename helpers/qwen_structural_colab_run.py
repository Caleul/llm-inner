"""Remote compiler regression; invoke exclusively via Access Broker colab_cli."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request


def main():
    archive = Path(os.environ.get('QWEN_COMPILER_ARCHIVE','/content/compiler-sources-current.tar.gz'))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    root = Path('/content/llm-inner-structural-compiler-'+digest[:12])
    root.mkdir(exist_ok=True)
    with tarfile.open(archive) as stream:
        stream.extractall(root, filter='data')
    environment = dict(os.environ, PYTHONPATH=str(root/'helpers'))
    if os.environ.get('QWEN_ASYNC_COMPILER_CHILD')!='1':
        snapshot=root/'source-snapshot.tar.gz'
        shutil.copyfile(archive,snapshot)
        environment.update(QWEN_COMPILER_ARCHIVE=str(snapshot),QWEN_ASYNC_COMPILER_CHILD='1')
        with (root/'coordinator.log').open('w') as log:
            process=subprocess.Popen([sys.executable,str(root/'helpers/qwen_structural_colab_run.py')],
                cwd=root,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        job={'pid':process.pid,'root':str(root),'archiveSha256':digest,'status':'running',
             'resultPath':str(root/'structural-regression.json')}
        (root/'job.json').write_text(json.dumps(job,indent=2)+'\n')
        print(json.dumps(job));return 0
    environment.update(RUSTUP_HOME=str(root/'.rustup'),CARGO_HOME=str(root/'.cargo'))
    rust=root/'.cargo/bin/rustc'
    if not rust.exists():
        installer=root/'rustup-init'
        with urllib.request.urlopen('https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init') as response:
            with installer.open('wb') as destination:shutil.copyfileobj(response,destination)
        installer.chmod(0o755)
        subprocess.run([str(installer),'-y','--no-modify-path','--profile','minimal','--default-toolchain','1.92.0'],
            env=environment,check=True)
    version=subprocess.run([str(rust),'-vV'],env=environment,check=True,capture_output=True,text=True).stdout
    if 'release: 1.92.0' not in version:raise ValueError('Pinned Rust compiler unavailable')
    environment['PATH']=str(root/'.cargo/bin')+os.pathsep+environment['PATH']
    suite_name='qwenStructuralCompilerPortable'
    command=json.loads((root/'docs/test-suite-map.json').read_text())['suites'][suite_name]['command']
    modules=command.split('python -m unittest ',1)[1].split()
    started = time.monotonic()
    with (root/'structural-regression.log').open('w') as log:
        result = subprocess.run([sys.executable, '-m', 'unittest', '-v', *modules],
            cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT)
    import sympy
    import resource
    report = {'archiveSha256': digest, 'python': sys.version, 'platform': platform.platform(),
        'sympy': sympy.__version__, 'rustc':version,'suite':suite_name,'modules': modules, 'exitCode': result.returncode,
        'seconds': time.monotonic()-started,
        'peakChildRSSBytes': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024,
        'acceleratorUsed': 'CPU', 'scope': 'Compiler regression only',
        'wholeModelCompiled': False, 'wholeModelParity': False}
    text=(root/'structural-regression.log').read_text()
    count=re.search(r'Ran (\d+) tests',text)
    report['testsExecuted']=int(count[1]) if count else None
    (root/'structural-regression.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))
    print((root/'structural-regression.log').read_text()[-12000:])
    return result.returncode


if __name__ == '__main__':
    raise SystemExit(main())

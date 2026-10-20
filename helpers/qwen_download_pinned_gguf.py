"""Download the exact compile-time GGUF input; never used by inference."""
import argparse,fcntl,hashlib,json,subprocess,time
from pathlib import Path

REVISION='71bc7b627595dc8a91039addd9c791ae548d6747'
SHA256='c600de0300ae8a0eb3a6c0b8b5561b8b96f16bd2c863c2a66c42de29d391a747'
SIZE=18973870528
NAME='Qwen3.8-27B-Q4_K_M.gguf'
URL=f'https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF/resolve/{REVISION}/{NAME}?download=true'

def download(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'download.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        report={'repository':'ggml-org/Qwen3.8-27B-GGUF','revision':REVISION,
                'file':NAME,'expectedSha256':SHA256,'expectedBytes':SIZE,'startedAt':time.time()}
        path=directory/NAME;partial=directory/(NAME+'.partial');manifest=directory/'download-manifest.json'
        def save(status):
            report.update(status=status,updatedAt=time.time());temp=manifest.with_suffix('.tmp')
            temp.write_text(json.dumps(report,indent=2)+'\n');temp.replace(manifest)
        save('downloading')
        if not path.exists():
            if partial.exists() and partial.stat().st_size>SIZE:raise ValueError('Oversized preserved partial')
            command=['curl','--fail','--location','--retry','5','--retry-delay','5',
                     '--connect-timeout','30','--continue-at','-','--output',str(partial),URL]
            with (directory/'download.log').open('ab') as log:
                result=subprocess.run(command,stdout=log,stderr=log)
            if result.returncode:
                report['exitCode']=result.returncode;save('download-failed');raise RuntimeError('Pinned GGUF download failed; partial preserved')
            source=partial
        else:source=path
        save('verifying')
        digest=hashlib.sha256()
        with source.open('rb') as stream:
            for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
        report.update(actualBytes=source.stat().st_size,actualSha256=digest.hexdigest())
        if report['actualBytes']!=SIZE or report['actualSha256']!=SHA256:
            save('verification-failed');raise ValueError('Downloaded GGUF identity mismatch; bytes preserved')
        if source==partial:partial.replace(path)
        report['verified']=True;save('verified');return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory');args=parser.parse_args()
    print(json.dumps(download(args.directory)),flush=True)

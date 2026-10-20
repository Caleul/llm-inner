"""Link complete immutable coefficient leaves into the owning function binary.

Rust functions load addresses of their associated constant leaves via inline
assembly. The pointer table and every byte are defined by the generated native
objects; no checkpoint/file lookup or external runtime variable is introduced.
"""
import hashlib,json,re
from pathlib import Path
from qwen_self_contained_run import timed


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()


class NativeConstants:
    def __init__(self,output,*,reuse=None):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True);self.records={}
        if reuse is not None:
            previous=json.loads((Path(reuse)/'manifest.json').read_text())
            for record in previous['leaves']:
                if digest(Path(record['object']))!=record['objectSha256']:raise ValueError('Native constant object changed before reuse')
                self.records[record['sourceSha256']]=record

    def incorporate(self,body):
        pattern=re.compile(r'let (coeff[123]_bytes)=include_bytes!\(("(?:[^"\\]|\\.)*")\);let (coeff[123])=send_bytes\(device,sel\("newBufferWithBytes:length:options:"\),(\1)\.as_ptr\(\) as \*const c_void,\1\.len\(\),0\);')
        def replace(match):
            name=match[1];path=Path(json.loads(match[2]));sha=digest(path);length=path.stat().st_size;symbol='qwenconst_'+sha
            if sha not in self.records:
                assembly=self.output/(sha+'.s');obj=assembly.with_suffix('.o')
                assembly.write_text('.section __DATA_CONST,__qwnweight,regular\n.p2align 12\n.globl _'+symbol+'\n.private_extern _'+symbol+'\n_'+symbol+':\n.incbin '+json.dumps(str(path.resolve()))+'\n')
                _,metrics=timed(['/usr/bin/clang','-arch','arm64','-c',str(assembly),'-o',str(obj)],stderr_path=assembly.with_suffix('.log'),timeout=300)
                if digest(path)!=sha:raise RuntimeError('Coefficient leaf changed during native emission')
                self.records[sha]={'sourceSha256':sha,'bytes':length,'object':str(obj.resolve()),'objectSha256':digest(obj),'symbol':symbol,'pointerSymbol':'qwenptr_'+sha,'compile':metrics}
            record=self.records[sha];ptr=record['pointerSymbol']
            replacement=f'let {name}:*const u8;std::arch::asm!("adrp {{ptr}},_{ptr}@PAGE","ldr {{ptr}},[{{ptr}},_{ptr}@PAGEOFF]",ptr=out(reg) {name},options(nostack,readonly,preserves_flags));'
            return replacement+f'let {match[3]}=send_bytes(device,sel("newBufferWithBytes:length:options:"),{name} as *const c_void,{length},0);'
        body=pattern.sub(replace,body)
        if re.search(r'let coeff[123]_bytes=include_bytes!',body):raise ValueError('Unincorporated coefficient producer')
        return body

    def finish(self):
        assembly=self.output/'pointer-table.s';lines=['.section __DATA_CONST,__qwnptr,regular','.p2align 3']
        for record in self.records.values():
            pointer=record['pointerSymbol'];lines+=['.globl _'+pointer,'.private_extern _'+pointer,'_'+pointer+':','.quad _'+record['symbol']]
        assembly.write_text('\n'.join(lines)+'\n');obj=assembly.with_suffix('.o');_,metrics=timed(['/usr/bin/clang','-arch','arm64','-c',str(assembly),'-o',str(obj)],stderr_path=assembly.with_suffix('.log'),timeout=300)
        report={'scope':'Complete compile-time constant leaves owned by output function','checkpointReadAtRuntime':False,'externalDataReadAtRuntime':False,'mutableRuntimeModelVariables':False,'leaves':list(self.records.values()),'pointerTable':{'object':str(obj.resolve()),'sha256':digest(obj),'compile':metrics}}
        (self.output/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
        return [str(obj.resolve())]+[record['object'] for record in self.records.values()],report

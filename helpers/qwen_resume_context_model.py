"""Finish a compiled candidate after rechecking its source and machine audit."""
import argparse,json,re
from pathlib import Path
from qwen_self_contained_run import digest
from qwen_context_payload import prepare,finish
from qwen_inline_stage_compilation import audit


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('candidate',type=Path);p.add_argument('base',type=Path);a=p.parse_args()
    folder=a.candidate;meta=folder/'emission.json';m=json.loads(meta.read_text())
    if m['status'] not in ('emitted-unvalidated','compiled-machine-audit-pending') or not m.get('sourceIsCompilerIntermediate'):raise ValueError('Unaudited compiled intermediate required')
    source=folder/'context.rs';raw=folder/'context-math.rs';assembly=folder/'context.s';binary=folder/'context'
    if digest(source)!=m['sourceSha256'] or digest(raw)!=m['rawSourceSha256']:raise ValueError('Compiled source changed')
    _,records,size,payload=prepare(raw.read_text(),a.base)
    if payload!=m['payload']:raise ValueError('Owning payload provenance changed')
    if binary.stat().st_size>=size:raise ValueError('Candidate already has a payload or exceeds code capacity')
    certificate=audit(assembly.read_text(),65,source=source.read_text())
    log=(folder/'compile.log').read_text();cpu=re.search(r'([0-9.]+)\s+real\s+([0-9.]+)\s+user\s+([0-9.]+)\s+sys',log)
    rss=re.search(r'(\d+)\s+maximum resident set size',log);foot=re.search(r'(\d+)\s+peak memory footprint',log)
    if not cpu or not rss or not foot or 'error: ' in log:raise ValueError('Completed compiler measurement required')
    metrics=m.get('compile') or {'wallSeconds':float(cpu[1]),'userSeconds':float(cpu[2]),'systemSeconds':float(cpu[3]),'peakRssBytes':int(rss[1]),'peakMemoryFootprintBytes':int(foot[1]),'metricsSource':'Existing completed compiler /usr/bin/time log','sampledProcessGroupPeakUnavailable':True}
    m.update(status='compiled-machine-audit-pending',compile=metrics,stageElimination=certificate,finalAssemblySha256=digest(assembly))
    meta.write_text(json.dumps(m,indent=2)+'\n')
    m.update(status='compiled-unvalidated',ownExecutablePayload=finish(binary,records,size,a.base),binarySha256=digest(binary))
    meta.write_text(json.dumps(m,indent=2)+'\n');print(json.dumps({'status':m['status'],'positions':m['positions'],'compile':metrics}))

if __name__=='__main__':main()

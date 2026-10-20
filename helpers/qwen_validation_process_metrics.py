"""Portable per-process validation metrics, never an inference backend."""
import os
import platform
import re
import signal
import subprocess
import time


def parse(stderr,system):
    text=stderr.decode(errors='replace')
    if system=='Darwin':
        rss=re.search(r'(\d+)\s+maximum resident set size',text)
        cpu=re.search(r'([0-9.]+)\s+real\s+([0-9.]+)\s+user\s+([0-9.]+)\s+sys',text)
        return {'peakRssBytes':int(rss[1]) if rss else None,
                'cpuUserSeconds':float(cpu[2]) if cpu else None,
                'cpuSystemSeconds':float(cpu[3]) if cpu else None}
    rows=re.findall(r'^QWEN_PROCESS_METRICS\|([0-9.]+)\|([0-9.]+)\|([0-9.]+)\|(\d+)\s*$',text,re.M)
    if not rows:return {'peakRssBytes':None,'cpuUserSeconds':None,'cpuSystemSeconds':None}
    _,user,system,rss=rows[-1]
    return {'peakRssBytes':int(rss)*1024,'cpuUserSeconds':float(user),'cpuSystemSeconds':float(system)}


def run(command,*,data,stderr_path,timeout):
    system=platform.system()
    if system not in ('Darwin','Linux'):raise ValueError('Untested process metrics platform')
    timing=['/usr/bin/time','-l'] if system=='Darwin' else ['/usr/bin/time','-f','\nQWEN_PROCESS_METRICS|%e|%U|%S|%M']
    started=time.monotonic();process=subprocess.Popen(timing+list(command),stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    try:stdout,stderr=process.communicate(data,timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid,signal.SIGTERM)
        try:stdout,stderr=process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL);stdout,stderr=process.communicate()
        stderr_path.write_bytes(stderr)
        raise TimeoutError('Complete validation process group exceeded its recorded deadline')
    stderr_path.write_bytes(stderr)
    metrics=dict(parse(stderr,system),wallSeconds=time.monotonic()-started,exitCode=process.returncode,
                 platform=system,timingScope='Complete joint and every independent call; host transport included')
    return stdout,metrics

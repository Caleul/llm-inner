"""Exact F32 word replay of a compiled primitive over the supplied corpus."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from qwen_self_contained_run import timed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','reference','output'):p.add_argument(key,type=Path)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((a.binary.parent/'emission.json').read_text())
    with np.load(a.reference) as r:x=r['inputs'];expected=r['expected']
    if x.dtype!=np.float32 or x.ndim!=1 or expected.dtype!=np.uint32 or expected.shape!=x.shape:raise ValueError('Full F32 word corpus required')
    raw,metrics=timed([str(a.binary.resolve())],data=x.astype('<f4').tobytes(),stderr_path=a.output/'run.log',timeout=900)
    actual=np.frombuffer(raw,dtype='<u4')
    if actual.shape!=expected.shape:raise ValueError('Missing primitive output coordinates')
    bad=actual!=expected;report={'scope':metadata['scope'],'wholeModelAdmitted':False,'primitive':metadata['primitive'],
        'comparisons':int(bad.size),'divergences':int(bad.sum()),'firstDivergences':np.where(bad)[0][:10].tolist(),'metrics':metrics,
        'binaryBytes':a.binary.stat().st_size,'binarySha256':hashlib.sha256(a.binary.read_bytes()).hexdigest(),'referenceSha256':hashlib.sha256(a.reference.read_bytes()).hexdigest()}
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if bad.any():raise SystemExit(1)


if __name__=='__main__':main()

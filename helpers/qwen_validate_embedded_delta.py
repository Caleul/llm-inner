"""Compare every output and F32 state word of compiled causal recurrence."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from qwen_self_contained_run import timed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('binary','reference','output'):p.add_argument(key,type=Path)
    p.add_argument('--repeats',type=int,default=1);a=p.parse_args()
    if a.repeats<1:raise ValueError('Positive repetition required')
    a.output.mkdir(parents=True,exist_ok=True)
    meta=json.loads((a.binary.parent/'emission.json').read_text());size=meta['inputCoordinates'];outputs=meta['outputCoordinates']
    with np.load(a.reference) as r:x=r['inputs'];expected=r['expected']
    if x.dtype!=np.float32 or x.ndim!=2 or x.shape[1]!=size or expected.dtype!=np.uint32 or expected.shape!=(len(x),outputs):raise ValueError('Complete F32 state/output reference required')
    x=np.tile(x,(a.repeats,1)).astype('<f4');expected=np.tile(expected,(a.repeats,1))
    raw,metrics=timed([str(a.binary.resolve())],data=x.tobytes(),stderr_path=a.output/'run.log',timeout=900)
    actual=np.frombuffer(raw,dtype='<u4').reshape(expected.shape);bad=actual!=expected;ys=meta['positions']*meta['valueHeads']*meta['valueWidth']
    first=np.argwhere(bad)[:10]
    report={'scope':meta['scope'],'wholeModelAdmitted':False,'comparisons':int(bad.size),'divergences':int(bad.sum()),'outputDivergences':int(bad[:,:ys].sum()),'stateDivergences':int(bad[:,ys:].sum()),
        'firstDivergences':[{'case':int(c),'coordinate':int(i),'actual':hex(int(actual[c,i])),'expected':hex(int(expected[c,i]))} for c,i in first],
        'metrics':metrics,'sameProcessForwards':len(x),'positions':meta['positions'],'keyHeads':meta['keyHeads'],'valueHeads':meta['valueHeads'],'valueWidth':meta['valueWidth'],
        'binaryBytes':a.binary.stat().st_size,'binarySha256':hashlib.sha256(a.binary.read_bytes()).hexdigest(),'referenceSha256':hashlib.sha256(a.reference.read_bytes()).hexdigest()}
    (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if bad.any():raise SystemExit(1)


if __name__=='__main__':main()

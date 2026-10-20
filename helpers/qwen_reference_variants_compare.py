"""Compare native BF16 logits under identical teacher-forced prefixes.

Capturing a matching greedy token never substitutes for comparing every word.
This report compares reference modes, not a compiled model.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def compare(directory, contexts):
    comparisons=[]
    for context in contexts:
        reports={mode:json.loads((directory/f'mlx-{mode}-{context}.json').read_text())
                 for mode in ('session','stateless')}
        prefixes=[np.load(directory/f'{mode}-{context}-embeddings.npy') for mode in reports]
        if prefixes[0].dtype!=np.float32 or prefixes[1].dtype!=np.float32:
            raise ValueError('Reference prefixes require F32 storage')
        if not np.array_equal(prefixes[0].view(np.uint32),prefixes[1].view(np.uint32)):
            raise ValueError('Teacher-forced prefixes differ')
        if len(reports['session']['steps'])!=len(reports['stateless']['steps']):
            raise ValueError('Reference step counts differ')
        for step in range(len(reports['session']['steps'])):
            values=[np.load(directory/f'{mode}-{context}-logits-{step}.npy') for mode in reports]
            if any(value.dtype!=np.uint16 or value.shape!=(248320,) for value in values):
                raise ValueError('Expected all248320 BF16 words for each reference mode')
            tokens=[int(((value.astype(np.uint32)<<16).view(np.float32)).argmax()) for value in values]
            if any(tokens[i]!=reports[mode]['steps'][step]['token'] for i,mode in enumerate(reports)):
                raise ValueError('Capture token metadata disagrees with logits')
            comparisons.append({'context':context,'step':step,'coordinates':248320,
                'mismatches':int(np.count_nonzero(values[0]!=values[1])),
                'sessionGreedyToken':tokens[0],'statelessGreedyToken':tokens[1],
                'identicalTeacherForcedPrefix':True})
    files={}
    for path in sorted(directory.iterdir()):
        if path.suffix in ('.npy','.json') and path.name!='capture-comparison.json':
            files[path.name]={'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    return {'scope':'Native MLX reference modes; not compiled-model parity',
        'performanceComparable':False,'reason':'Capture alone does not certify isolated benchmark conditions',
        'comparisons':comparisons,'files':files}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--contexts',type=int,nargs='+',default=[1,4,16])
    args=parser.parse_args();report=compare(args.directory,args.contexts)
    (args.directory/'capture-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['comparisons']))


if __name__=='__main__':main()

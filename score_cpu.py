"""Collect validation, calibration, and development-only novelty logits for CPU delivery."""
import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import zipfile
from deployment_model import cpu_load
from phase2 import predict
from prepare import ARCHIVE,CACHE,resize,sha
from probe_calibration import cohorts

def score(run):
    net,b=cpu_load(run)
    states=cohorts()
    x=np.load(CACHE,mmap_mode='r')
    assert sha(CACHE)==b['meta']['cache_sha']
    with zipfile.ZipFile(ARCHIVE) as z:
        def fetch(part,unknown):
            if not unknown:return x[part.index.to_numpy()]
            return np.stack([resize(cv2.imdecode(np.frombuffer(z.read(p),np.uint8),0)) for p in part.path])
        for name,df in zip(('cal','val','unknown'),states):
            out=Path('reports')/run.name/f'{name}-cpu.npz'
            if out.exists():
                with np.load(out) as f:
                    assert f['weights']==sha(run/'best.pt')
                    np.testing.assert_array_equal(f['ids'],df.annotation_id)
                continue
            pieces=[]
            for start in range(0,len(df),128):
                if Path('overnight/STOP').exists():return
                arr=fetch(df.iloc[start:start+128],name=='unknown')
                pieces.append(predict(net,torch.from_numpy(arr)[:,None],b['config'],b['meta']).numpy())
            np.savez_compressed(out,x=np.vstack(pieces),ids=df.annotation_id.to_numpy(),weights=sha(run/'best.pt'))
            print(out,flush=True)

if __name__=='__main__':
    score(Path(sys.argv[1]))

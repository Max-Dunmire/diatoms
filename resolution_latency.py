"""Measure batch-one CPU latency on the same 100 validation examples at each size."""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from cpu_reference import replay
from deployment_model import cpu_load
from phase2 import transform
from prepare import CACHE,sha
from resolution_report import CONTROL,ROOT,OUT,read,inputs
from pathlib import Path


@torch.inference_mode()
def measure(size):
    df,_,_=inputs()
    targets=df.sample(n=120,random_state=42)
    if size==96:
        run=CONTROL
        data=CACHE
        idx=targets.index.to_numpy()
    else:
        run=ROOT/f'runs/P5-C-{size}-d100v1-s42'
        data=ROOT/f'data/crops-{size}.npy'
        records=pd.read_csv(ROOT/'manifests/active.csv.gz')
        idx=pd.Index(records.annotation_id).get_indexer(targets.annotation_id)
        assert idx.min()>=0 and records.iloc[idx].split.eq('val').all()
        z,info=replay(run)
        dest=Path('reports')/run.name
        dest.mkdir(parents=True,exist_ok=True)
        info['reference_source']='local CPU alongside fixed GPU logits'
        (dest/'cpu_replay.json').write_text(json.dumps(info,indent=2))
        np.save(dest/'reference.npy',z.numpy())
        print(info,flush=True)
    net,b=cpu_load(run)
    assert sha(data)==b['meta']['cache_sha']
    x=torch.from_numpy(np.load(data,mmap_mode='r')[idx])[:,None]
    assert x.shape==(120,1,size,size)
    times=[]
    for crop in x.split(1):
        start=time.perf_counter()
        net(transform(crop,b['config'],b['meta']))
        times.append(1000*(time.perf_counter()-start))
    out=pd.DataFrame(dict(id=targets.annotation_id.to_numpy()[20:],ms=times[20:]))
    out.to_csv(OUT/f'cpu-{size}.csv',index=False)
    print(size,torch.get_num_threads(),torch.__version__,out.ms.median(),out.ms.quantile(.95))


if __name__=='__main__':
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True,parents=True)
    for arg in sys.argv[1:]:
        measure(int(arg))

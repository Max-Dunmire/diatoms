"""Local development inference for a larger ConvNeXt branch, including calibration."""
from pathlib import Path
import json
import sys
import zipfile
import cv2
import torch
import numpy as np
import pandas as pd

from deployment_model import cpu_load
from phase2 import transform
from prepare import ARCHIVE, sha
from probe_calibration import cohorts
from resolution_cache import ROOT


def native(archive,path,size):
    gray=cv2.imdecode(np.frombuffer(archive.read(path),np.uint8),0)
    scale=size/max(gray.shape)
    h,w=[max(1,round(n*scale)) for n in gray.shape]
    a,b=(size-h)//2,(size-w)//2
    padded=np.full((size,size),round(gray.mean()),np.uint8)
    padded[a:a+h,b:b+w]=cv2.resize(gray,(w,h),interpolation=cv2.INTER_AREA)
    return padded


@torch.inference_mode()
def run(size,folder=None):
    if folder is None:
        folder=ROOT/f'runs/P5-C-{size}-d100v1-s42'
    net,b=cpu_load(folder)
    net=net.to(memory_format=torch.channels_last).eval()
    assert b['config']['resolution']==size
    cache=ROOT/f'data/crops-{size}.npy'
    assert sha(cache)==b['meta']['cache_sha']
    pixels=np.load(cache,mmap_mode='r')
    ids=pd.Index(pd.read_csv(ROOT/'manifests/active.csv.gz').annotation_id)
    assert sha(ROOT/'manifests/active.csv.gz')==b['meta']['manifest_sha']
    weights=sha(folder/'best.pt')
    with zipfile.ZipFile(ARCHIVE) as archive:
        for tag,df in zip(('cal','val','unknown'),cohorts()):
            out=Path('reports')/folder.name/f'{tag}-cpu.npz'
            if out.exists():
                with np.load(out) as f:
                    assert np.array_equal(f['ids'],df.annotation_id) and f['weights']==weights
                continue
            parts=[]
            for i in range(0,len(df),32):
                if Path('overnight/STOP').exists():
                    return
                rows=df.iloc[i:i+32]
                if tag=='val':
                    idx=ids.get_indexer(rows.annotation_id)
                    assert idx.min()>=0
                    arr=pixels[idx]
                else:
                    arr=np.stack([native(archive,p,size) for p in rows.path])
                x=transform(torch.from_numpy(arr)[:,None],b['config'],b['meta'])
                parts.append(net(x.contiguous(memory_format=torch.channels_last)).numpy())
                if i%1024==0: print(tag,i,flush=True)
            logits=np.vstack(parts)
            assert np.isfinite(logits).all()
            np.savez_compressed(out,x=logits,ids=df.annotation_id.to_numpy(),weights=weights)
            print(out,flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))

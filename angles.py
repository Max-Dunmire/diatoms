"""P5-A validation diagnostic. Off-axis rotation also changes scale and interpolation."""
from pathlib import Path
import time
import json
import cv2
import numpy as np
import pandas as pd
import torch
from prepare import TABLE,CACHE
from phase2 import load_best,predict

def rotate(x,degrees=45):
    # Fit all four corners inside the square. Never crop the ends.
    mat=cv2.getRotationMatrix2D((47.5,47.5),degrees,2**-.5)
    return cv2.warpAffine(x,mat,(96,96),borderValue=round(x.mean()))

def main():
    d=pd.read_csv(TABLE)
    val=d[d.split=='val'].sample(1024,random_state=42)
    x=np.load(CACHE,mmap_mode='r')[val.index]
    diagonal=np.stack([rotate(im) for im in x])
    smaller=np.stack([rotate(im,0) for im in x])
    rows=[]
    for name in ['P2-00','P2-02']:
        out=Path('reports')/f'{name}-d100v1-s42'
        out.mkdir(exist_ok=True)
        net,best=load_best(Path('runs')/out.name,'cpu')
        y=pd.Index(best['meta']['labels']).get_indexer(val.species)
        pred=[]
        elapsed=[]
        for deg in [*range(0,360,45),360]:
            if Path('overnight/STOP').exists():return
            path=out/f'angle-{deg}.npz'
            if not path.exists():
                start=time.perf_counter()
                prob=predict(net,torch.from_numpy(smaller if deg==360 else diagonal if deg%90 else x)[:,None],
                    best['config'],best['meta'],(deg%360)//90).softmax(1).numpy()
                sec=time.perf_counter()-start
                np.savez_compressed(path,specimen=val.annotation_id.to_numpy(),prob=prob,seconds=sec)
            with np.load(path) as f:
                assert np.array_equal(f['specimen'],val.annotation_id)
                pred.append(f['prob'])
                elapsed.append(float(f['seconds']))
        pred.append(np.mean(pred[:8:2],axis=0))
        elapsed.append(sum(elapsed[:8:2]))
        for angle,p,t in zip([*range(0,360,45),'scale-only','four-view'],pred,elapsed):
            rows.append(dict(recipe=name,angle=angle,top1=(p.argmax(1)==y).mean(),
                changed=(p.argmax(1)!=pred[0].argmax(1)).mean(),
                confidence_delta=(p.max(1)-pred[0].max(1)).mean(),seconds=t))
        pd.DataFrame(rows).to_csv('reports/angles.csv',index=False)

if __name__=='__main__':
    main()

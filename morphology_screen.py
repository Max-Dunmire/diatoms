"""Controlled sensitivity checks. No retraining and no new test data."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from prepare import sha,CACHE
from grouped import DATA,INFO
import phase2

def perturb(x):
    # Rotations by multiples of 90 are exact. The two 45-degree controls
    # scale by the same factor to separate interpolation and size effects.
    def warp(im,theta):
        matrix=cv2.getRotationMatrix2D((47.5,47.5),theta,2**-.5)
        return cv2.warpAffine(im,matrix,(96,96),borderValue=round(im.mean()))
    yield 'original',x
    for i in [1,2,3]:
        yield str(i*90),np.rot90(x,i,axes=(1,2)).copy()
    for angle,label in [(0,'scale'),(45,'45')]:
        yield label,np.stack([warp(im,angle) for im in x])
    for sigma in [.7,1.5]:
        yield f'blur-{sigma}',np.stack([cv2.GaussianBlur(im,(0,0),sigma) for im in x])
    yield 'contrast-75',np.clip((x-x.mean((1,2),keepdims=True))*.75+x.mean((1,2),keepdims=True),0,255).round().astype(np.uint8)

def run():
    import pandas as pd
    root=Path('runs/P3-06-d100v1-s42')
    net,best=phase2.load_best(root,'cuda')
    meta=json.loads(INFO.read_text())
    assert sha(DATA)==meta['manifest_sha'] and sha(CACHE)==meta['cache_sha']
    val=pd.read_csv(DATA).query("split=='val'")
    rows=val.sample(1024,random_state=42)
    x=np.load(CACHE,mmap_mode='r')[rows.index]
    y=pd.Index(meta['labels']).get_indexer(rows.species)
    probs={}
    for key,arr in perturb(x):
        probs[key]=phase2.predict(net,torch.from_numpy(arr)[:,None],best['config'],meta).softmax(1).cpu().numpy()
    probs['average-four']=np.mean([probs[k] for k in ('original','90','180','270')],axis=0)
    np.savez_compressed('sensitivity.npz',ids=rows.annotation_id.to_numpy(),truth=y,weights=sha(root/'best.pt'),**probs)

def report():
    import pandas as pd
    import torch
    root=Path('data/runpod-p306/runs/P3-06-d100v1-s42')
    out=Path('reports')/root.name
    with np.load(out/'sensitivity.npz') as f,np.load(root/'validation.npz') as v:
        assert f['weights']==sha(root/'best.pt')
        i=pd.Index(v['specimen']).get_indexer(f['ids'])
        assert min(i)>=0 and len(np.unique(i))==len(i)==1024
        y=f['truth']
        np.testing.assert_array_equal(y,v['truth'][i])
        original=f['original'].argmax(1)
        np.testing.assert_array_equal(original,v['logits'][i].argmax(1))
        rows=[]
        for key in f.files[3:]:
            p=f[key]
            rank=np.argsort(-p,axis=1,kind='stable')
            rows.append(dict(condition=key,top1=(rank[:,0]==y).mean(),top3=(rank[:,:3]==y[:,None]).any(1).mean(),
                             changed=(rank[:,0]!=original).mean(),confidence=p.max(1).mean()))
    result=pd.DataFrame(rows)
    print(result)
    result.to_csv(out/'sensitivity.csv',index=False)

if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--gpu']:
        run()
    else:
        report()

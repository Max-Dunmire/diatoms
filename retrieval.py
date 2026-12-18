"""Evaluate frozen vectors without exposing other partitions to retrieval."""
import json
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from frozen import source, GROUPS, REV, sha
from metrics import metrics

def read(root):
    meta=json.loads((root/'meta.json').read_text())
    assert hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()==root.name
    assert meta['revision']==REV and meta['groups']==sha(GROUPS)
    d=source()
    frames=[]
    arrays=[]
    for split in ['train','val']:
        a=d[d.grouped==split]
        parts=[]
        for i in range(0,len(a),512):
            p=root/f'{split}-{i}.npz'
            with np.load(p) as f:
                assert f['key']==root.name and f['split']==split
                assert np.array_equal(a.annotation_id.iloc[i:i+512],f['ids'])
                parts.append(f['features'])
        x=np.concatenate(parts)
        assert x.shape==(len(a),3,384) and np.isfinite(x).all()
        frames.append(a)
        arrays.append(x)
    assert not set(frames[0].parent)&set(frames[1].parent)
    return *frames,*arrays

def votes(indices,labels,n,k):
    # Ties by first occurrence. Unvoted classes ordered by nearest centroid separately.
    out=np.zeros((len(indices),n))
    for j in range(k):
        out[np.arange(len(out)),labels[indices[:,j]]]+=1+2.**(-j-1)
    return out

def evaluate(root):
    train,val,x,v=read(root)
    meta=json.loads(Path('manifests/parent-train-v1.json').read_text())
    labels=pd.Index(meta['labels'])
    a,y=labels.get_indexer(train.species),labels.get_indexer(val.species)
    assert min(a.min(),y.min())>=0
    counts=np.bincount(a)
    assert counts.tolist()==meta['counts']
    out=Path('reports/P4-01')/root.name
    out.mkdir(parents=True,exist_ok=True)
    summary={}
    for j,rep in enumerate(['cls','mean','masked']):
        if Path('overnight/STOP').exists():
            return
        norm=torch.nn.functional.normalize
        bank=norm(torch.from_numpy(x[:,j]))
        q=norm(torch.from_numpy(v[:,j]))
        centers=norm(torch.stack([bank[a==i].mean(0) for i in range(len(labels))]))
        cosine=(q@centers.T).numpy()
        scores={'centroid':cosine}
        hits=[]
        for b in q.split(256):
            if Path('overnight/STOP').exists():
                return
            hits.append((b@bank.T).topk(15))
        ix=torch.cat([h.indices for h in hits]).numpy()
        sim=torch.cat([h.values for h in hits]).numpy()
        for k in (1,5,15):
            scores[f'k{k}']=votes(ix,a,len(labels),k)+cosine*1e-7
        for name,s in scores.items():
            m=metrics(y,s,counts)
            (out/f'{rep}-{name}.json').write_text(json.dumps(m,indent=2))
            summary[rep+'-'+name]={k:m[k] for k in ('macro_f1','top1','top3')}
            summary[rep+'-'+name]['rare_recall']=m['rare']['recall']
        np.savez_compressed(out/f'{rep}.npz',**scores,truth=y,specimen=val.annotation_id.to_numpy(),
                            references=train.annotation_id.to_numpy()[ix],similarities=sim)
        print(rep,summary[rep+'-centroid'],flush=True)
    pd.DataFrame(summary).T.to_csv(out/'comparison.csv')

if __name__=='__main__':
    evaluate(Path(sys.argv[1]))

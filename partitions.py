"""Metadata-only D100 development protocols. Never evaluate a classifier here."""
import json
import numpy as np
import pandas as pd
from prepare import TABLE, META, sha, CACHE
from pathlib import Path

def parent(names):
    return names.str.replace(r'(?i)(?:\.chunk\d+)?\.tif$','',regex=True)

def assign(counts):
    # Search fixed-size parent partitions on metadata alone.
    rng = np.random.default_rng(42)
    x = counts.to_numpy()
    n = len(x)
    target = np.array([.6,.2,.2])
    best = np.inf
    for _ in range(10000):
        idx = rng.permutation(n)
        bins = np.split(idx,[round(.6*n),round(.8*n)])
        a = np.stack([x[b].sum(0) for b in bins])
        cost = (100*(a[0]==0).sum() + (a[1:]==0).sum()
                + ((a/x.sum(0)-target[:,None])**2).sum()
                + 100*((a.sum(1)/x.sum()-target)**2).sum())
        if cost < best:
            best = cost
            out = pd.Series(index=counts.index,dtype=str)
            for ids, label in zip(bins,['train','val','test']):
                out.iloc[ids] = label
    return out

def nested(train):
    x = train[['annotation_id','species']].sort_values('annotation_id').sample(frac=1,random_state=42)
    groups = x.groupby('species')
    rank = groups.cumcount()
    size = groups.species.transform('size')
    for pct in (1,5,10,25,50,100):
        x[str(pct)] = (rank < (size*pct/100).round().clip(lower=1)).astype(int)
    return x.sort_values('annotation_id')

def build():
    meta = json.loads(META.read_text())
    assert sha(TABLE)==meta['manifest_sha'] and sha(CACHE)==meta['cache_sha']
    d = pd.read_csv(TABLE)
    d['parent'] = parent(d.image_filename)
    assert d.groupby('image_id').parent.nunique().max()==1
    counts = pd.crosstab(d.parent,d.species)
    counts.to_csv('reports/parent_counts.csv')
    d['grouped'] = d.parent.map(assign(counts))
    assert d.grouped.notna().all() and d.groupby('parent').grouped.nunique().max()==1
    path = Path('manifests/parent-v1.csv')
    d[['annotation_id','image_id','parent','grouped']].to_csv(path,index=False)
    support = pd.crosstab(d.species,d.grouped)
    support['sources'] = (counts>0).sum()
    support.to_csv('reports/parent_support.csv')
    summary = dict(sha256=sha(path),parents=len(counts),single=support.index[support.sources==1].tolist())
    x = np.load(CACHE,mmap_mode='r')
    for key,g in d.groupby('grouped'):
        summary[key] = dict(parents=g.parent.nunique(),species=g.species.nunique(),rows=len(g),
            unsupported=int((~g.species.isin(support.index[support.train>0])).sum()))
        if key=='train':
            hist = sum(np.bincount(x[i].ravel(),minlength=256) for i in np.array_split(g.index.to_numpy(),100))
            v = np.arange(256)/255
            mu = np.average(v,weights=hist)
            summary.update(mean=mu,std=np.sqrt(np.dot(hist,(v-mu)**2)/(hist.sum()-1)))
    for name,s in [('official',d.split),('parent',d.grouped)]:
        sub = nested(d[s=='train'])
        sub.to_csv(f'manifests/{name}-nested42.csv',index=False)
        summary[name+'_labels'] = {k:[int(sub[k].sum()),float(sub[k].mean())] for k in sub.columns[2:]}
    Path('reports/partitions.json').write_text(json.dumps(summary,indent=2))
    print(summary)

if __name__=='__main__':
    build()

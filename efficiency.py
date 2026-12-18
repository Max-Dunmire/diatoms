"""Nested cosine centroid diagnostics. Frozen encoder uses no labels here."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from retrieval import read
from metrics import metrics

def curve(root):
    train,val,x,v=read(root)
    labels=pd.Index(sorted(train.species.unique()))
    a=labels.get_indexer(train.species)
    y=labels.get_indexer(val.species)
    sub=pd.read_csv('manifests/parent-nested42.csv').set_index('annotation_id').loc[train.annotation_id]
    assert np.array_equal(sub.species,train.species)
    rows=[]
    normalize=torch.nn.functional.normalize
    bank=normalize(torch.tensor(x[:,0]))
    q=normalize(torch.tensor(v[:,0]))
    for pct in ['10','100','1','5','25','50']:
        keep=sub[pct].to_numpy()==1
        c=normalize(torch.stack([bank[(a==i)&keep].mean(0) for i in range(len(labels))]))
        m=metrics(y,(q@c.T).numpy(),np.bincount(a))
        rows.append(dict(pct=int(pct),examples=int(keep.sum()),fraction=keep.mean(),
            top3=m['top3'],macro_f1=m['macro_f1'],rare=m['rare']['recall']))
    tab=pd.DataFrame(rows).sort_values('pct')
    tab.to_csv(Path('reports/P4-01')/root.name/'nested.csv',index=False)
    print(tab)
if __name__=='__main__':
    curve(Path(sys.argv[1]))

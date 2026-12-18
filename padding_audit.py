"""Cross-parent matching diagnostics. Only the dimensions of the fitted crop are visible."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

def report(d):
    dims=d[['height','width']].to_numpy()
    sizes=np.maximum(1,np.rint(96*dims/dims.max(1)[:,None])).astype(int)
    key=sizes[:,0]*100+sizes[:,1]
    train=d[d.split=='train']
    val=d[d.split=='val']
    labels=pd.Index(sorted(train.species.unique()))
    hist=pd.crosstab(key[train.index],train.species).reindex(columns=labels,fill_value=0)
    global_counts=hist.sum(axis=0).to_numpy()
    prior=global_counts/global_counts.sum()
    neighbors=hist.reindex(key[val.index],fill_value=0).to_numpy()
    n=neighbors.sum(1)
    y=labels.get_indexer(val.species)
    expected=np.divide(neighbors[np.arange(len(y)),y],n,out=prior[y].copy(),where=n>0)
    def hit(weights):
        rank=np.argsort(-weights,axis=1,kind='stable')
        return dict(top1=float((rank[:,0]==y).mean()),top3=float((rank[:,:3]==y[:,None]).any(1).mean()))
    return dict(matched=int((n>0).sum()),validation=len(val),random_training_neighbor=float(prior[y].mean()),
        random_same_padding=float(expected.mean()),overall_frequency=hit(prior[None]),
        same_padding_frequency=hit(neighbors+prior[None]))
if __name__=='__main__':
    result=report(pd.read_csv('manifests/parent-train-v1.csv.gz'))
    Path('reports/padding.json').write_text(json.dumps(result,indent=2))
    print(result)

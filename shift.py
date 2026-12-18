"""Paired parent bootstrap of grouped validation metrics."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from metrics import metrics

def bootstrap(y,preds,parents,k=101,n=5000):
    # Score the same present true classes in each resample.
    groups,idx=np.unique(parents,return_inverse=True)
    w=np.random.default_rng(42).multinomial(len(groups),np.ones(len(groups))/len(groups),size=n)
    w=np.vstack([np.ones(len(groups),dtype=int),w]).astype(float)
    def counts(labels,mask):
        x=np.zeros((len(groups),k))
        np.add.at(x,(idx,labels),mask)
        return w@x
    support=counts(y,1)
    present=support>0
    def score(rank):
        pred=rank[:,0]
        tp=counts(y,pred==y)
        guesses=counts(pred,1)
        f1=(2*tp/(support+guesses).clip(min=1)).sum(1)/present.sum(1)
        top3=counts(y,(rank[:,:3]==y[:,None]).any(1)).sum(1)/support.sum(1)
        return np.stack([f1,top3],axis=1)
    return np.stack([score(r) for r in preds])

def grouped(run,d,meta):
    with np.load(run/'validation.npz') as a:
        assert np.array_equal(a['specimen'],d.annotation_id)
        assert np.array_equal(a['source'],d.image_id)
        y=pd.Index(meta['labels']).get_indexer(d.species)
        assert np.array_equal(a['truth'],y)
        m=metrics(y,a['logits'],meta['counts'])
        saved=json.loads((run/'validation.json').read_text())
        assert all(saved[key]==v for key,v in m.items())
        return np.argsort(-a['logits'],axis=1,kind='stable')

def grouped_run(name):
    # Keep the historical Colab checkpoint and prefer completed Runpod exports.
    port=Path('data/runpod-p306/runs')/name
    if (port/'validation.json').exists():
        return port
    return Path('runs')/name


def compare():
    d=pd.read_csv('manifests/parent-train-v1.csv.gz').query("split=='val'")
    meta=json.loads(Path('manifests/parent-train-v1.json').read_text())
    y=pd.Index(meta['labels']).get_indexer(d.species)
    keys=['P3-00','P3-06']
    preds=[grouped(grouped_run(key+'-d100v1-s42'),d,meta) for key in keys]
    a,b=bootstrap(y,preds,d.parent.to_numpy())
    out={}
    for key,x in zip(keys+['delta'],[a,b,b-a]):
        out[key]=dict(point=x[0].tolist(),ci95=np.quantile(x[1:],[.025,.975],axis=0).tolist())
    out.update(order=['macro_f1','top3'],parents=d.parent.nunique(),resamples=5000,seed=42)
    Path('reports/shift.json').write_text(json.dumps(out,indent=2))
    print(out)

if __name__=='__main__':
    compare()

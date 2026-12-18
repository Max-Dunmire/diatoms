"""Recalculate validation comparisons on exactly the same specimens and parents."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from metrics import metrics
from shift import bootstrap,grouped_run
from bundle import bundle
from prepare import sha

def inputs():
    df=pd.read_csv('manifests/parent-train-v1.csv.gz').query("split=='val'")
    meta=json.loads(Path('manifests/parent-train-v1.json').read_text())
    y=pd.Index(meta['labels']).get_indexer(df.species)
    return df,meta,y

def load(folder,df,y):
    with np.load(folder/'validation.npz') as f:
        for field,v in [('specimen',df.annotation_id),('truth',y),('source',df.image_id)]:
            np.testing.assert_array_equal(f[field],v)
        return f['logits']

def compare():
    df,meta,y=inputs()
    preds={}
    runs=['P3-00','P3-06','P6A-00-10','P6A-06-10','P4-04','P4-05','P4-02','P4-03a','P4-03b']
    for key in runs:
        run=grouped_run(key+'-d100v1-s42')
        if not (run/'validation.json').exists():continue
        bundle(run,True)
        saved=json.loads((run/'validation.json').read_text())
        z=load(run,df,y)
        m=metrics(y,z,meta['counts'])
        assert all(saved[k]==v for k,v in m.items())
        preds[key]=z
    for h in ('linear','mlp'):
        heads=[]
        for seed in (42,43,44):
            folder=Path(f'runs/P4-01-cls-{h}-s{seed}')
            if not (folder/'metrics.json').exists():continue
            z=load(folder,df,y)
            assert metrics(y,z,meta['counts'])==json.loads((folder/'metrics.json').read_text())['metrics']
            heads.append(z)
            if seed==42:preds['DINO-'+h]=z
        if len(heads)==3:preds['DINO-'+h+'-3']=np.mean(heads,axis=0)
    ranks=[np.argsort(-z,axis=1,kind='stable') for z in preds.values()]
    scores=bootstrap(y,ranks,df.parent.to_numpy())
    baseline=list(preds).index('P3-06')
    rows=[]
    rare=np.asarray(meta['counts'])[y]<100
    for j,(name,z) in enumerate(preds.items()):
        m=metrics(y,z,meta['counts'])
        hit=(ranks[j][:,:3]==y[:,None]).any(1)
        row=dict(model=name,**{k:m[k] for k in ('macro_f1','top1','top3','top5','balanced_accuracy')},
                 rare_recall=m['rare']['recall'],rare_top3=hit[rare].mean())
        for i,key in enumerate(['f1','top3']):
            diff=scores[j,:,i]-scores[baseline,:,i]
            row[key+'_delta']=diff[0]
            row[key+'_lo'],row[key+'_hi']=np.quantile(diff[1:],[.025,.975])
        rows.append(row)
    out=pd.DataFrame(rows)
    out.to_csv('reports/grouped-models.csv',index=False)
    print(out.round(4).to_string(index=False))

if __name__=='__main__':
    compare()

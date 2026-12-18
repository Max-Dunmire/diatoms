"""Official validation analysis, with overlap flags for annotation review."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from prepare import TABLE,META

def analyze(run):
    d=pd.read_csv(TABLE)
    if run.name.startswith(('P3-','P4-','P6A-')):
        d=pd.read_csv('manifests/parent-train-v1.csv.gz')
    v=d[d.split=='val'].copy()
    labels=json.loads(META.read_text())['labels']
    with np.load(run/'validation.npz') as f:
        assert np.array_equal(v.annotation_id,f['specimen'])
        assert np.array_equal(v.image_id,f['source'])
        assert np.array_equal(pd.Index(labels).get_indexer(v.species),f['truth'])
        rank=np.argsort(-f['logits'],kind='stable',axis=1)
        v['prediction']=np.array(labels)[rank[:,0]]
        v['correct']=v.species==v.prediction
        v['top3']=(rank[:,:3]==f['truth'][:,None]).any(1)
    out=Path('reports')/run.name
    out.mkdir(exist_ok=True)
    cm=pd.crosstab(v.species,v.prediction).reindex(index=labels,columns=labels,fill_value=0)
    cm.to_csv(out/'confusion.csv')
    cm.div(cm.sum(axis=1),axis=0).to_csv(out/'conditional.csv')
    pairs=v[~v.correct].groupby(['species','prediction']).size().rename('count').reset_index()
    pairs['support']=pairs.species.map(v.species.value_counts())
    pairs['rate']=pairs['count']/pairs.support
    pairs['same_genus']=pairs.species.str.split().str[0]==pairs.prediction.str.split().str[0]
    for key in ['count','rate']:
        pairs.sort_values(key,ascending=False).to_csv(out/f'by_{key}.csv',index=False)
    a,b=v[['width','height']].min(axis=1),v[['width','height']].max(axis=1)
    v['aspect']=pd.cut(b/a,[0,2,4,8,np.inf])
    v['long_side']=pd.cut(b,[0,96,224,448,np.inf])
    v['frequency']=pd.cut(v.species.map(d[d.split=='train'].species.value_counts()),[0,99,299,np.inf])
    p=pd.read_csv('reports/overlap.csv')
    ids=set()
    for i,j in [(p.p,p.q),(p.q,p.p)]:
        ids.update(i[d.split.to_numpy()[j]=='train'])
    v['train_overlap']=v.index.isin(ids)
    for key in ['train_overlap','image_id','frequency','aspect','long_side']:
        v.groupby(key,observed=True).agg(n=('correct','size'),top1=('correct','mean'),
            top3=('top3','mean')).to_csv(out/f'{key}.csv')
    v[['annotation_id','species','prediction','correct','train_overlap']].to_csv(out/'review.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    analyze(p.parse_args().run)

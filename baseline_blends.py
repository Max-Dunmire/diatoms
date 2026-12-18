"""Contrast adding frozen DINOv2 at each resolution using paired CPU results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from calibration import anomaly
from metrics import metrics
from probe_calibration import cohorts
from shift import bootstrap

def report():
    cal,val,u=cohorts()
    meta=json.loads(Path('manifests/parent-train-v1.json').read_text())
    y=pd.Index(meta['labels']).get_indexer(val.species)
    assert y.min()>=0
    rare=np.asarray(meta['counts'])[y]<100
    rows,ranks=[],[]
    for size in (96,160,224):
        cnn='P4-02-d100v1-s42' if size==96 else f'P5-C-{size}-d100v1-s42'
        mix='convnext-blend' if size==96 else f'convnext-{size}-blend'
        for name in (cnn,mix):
            root=Path('reports')/name/'confidence'
            info=json.loads((root/'results.json').read_text())
            temp=info['temperature']
            with np.load(root/'known.npz') as f:
                assert np.array_equal(cal.annotation_id,f['calibration_ids'])
                assert np.array_equal(val.annotation_id,f['validation_ids'])
                z=f['validation']
                threshold=np.quantile(anomaly(f['calibration'],temp)['entropy'],.5,method='higher')
            unknown=pd.read_csv(root/'unknown_scores.csv')
            assert np.array_equal(unknown.annotation_id,u.annotation_id)
            m=metrics(y,z,meta['counts'])
            rank=np.argsort(-z,axis=1,kind='stable')
            ranks.append(rank)
            hit=(rank[:,:3]==y[:,None]).any(1)
            expand=anomaly(z,temp)['entropy']>=threshold
            visible=hit|(expand & (rank[:,3:5]==y[:,None]).any(1))
            rows.append(dict(size=size,blend=name==mix,model=name,temperature=temp,
                             macro_f1=m['macro_f1'],top1=m['top1'],top3=m['top3'],
                             rare_top3=hit[rare].mean(),rare_hits=hit[rare].sum(),
                             mean_length=3+2*expand.mean(),visible=visible.mean(),
                             visible_rare=visible[rare].mean(),ece=info['scaled']['ece'],
                             unsupported_short=(unknown.entropy<threshold).sum()))
    s=bootstrap(y,ranks,val.parent.to_numpy())
    for i in (1,3,5):
        for j,key in enumerate(('macro_f1','top3')):
            delta=s[i,:,j]-s[i-1,:,j]
            rows[i][key+'_gain']=delta[0]
            rows[i][key+'_lo'],rows[i][key+'_hi']=np.quantile(delta[1:],[.025,.975])
    out=Path('reports/baselines')
    table=pd.DataFrame(rows).merge(pd.read_csv(out/'latency.csv'),on=['size','blend'],validate='one_to_one')
    assert len(table)==6
    table.to_csv(out/'blends.csv',index=False)
    print(table.round(4).to_string(index=False))

if __name__=='__main__':
    report()

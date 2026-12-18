"""Evaluate the frozen 3/5 display policy, including all unsupported development crops."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from calibration import anomaly
from stable_cpu import model,out
from probe_calibration import cohorts
from ensemble import cpu_scores
from metrics import metrics
from prepare import sha
from shift import bootstrap

def study():
    cal,val,u=sets=cohorts()
    folder=out/'confidence'
    conf=json.loads((folder/'results.json').read_text())
    assert conf['weights']==sha(model/'best.pt')
    meta=json.loads(Path('manifests/parent-train-v1.json').read_text())
    labels=pd.Index(meta['labels'])
    y=labels.get_indexer(val.species)
    rare=np.array(meta['counts'])[y]<100
    x,z,v=cpu_scores(model,sets)
    m=metrics(y,z,meta['counts'])
    t=conf['temperature']
    threshold=float(np.quantile(anomaly(x,t)['entropy'],.5,method='higher'))
    e=anomaly(z,t)['entropy']
    ue=anomaly(v,t)['entropy']
    rank=np.argsort(-z,axis=1,kind='stable')
    hit=(rank[:,:3]==y[:,None]).any(1)
    expand=e>=threshold
    visible=hit|(expand&(rank[:,3:5]==y[:,None]).any(1))
    with np.load('reports/P5-C-224-d100v1-s42/confidence/known.npz') as f:
        np.testing.assert_array_equal(f['validation_ids'],val.annotation_id)
        base=np.argsort(-f['validation'],axis=1,kind='stable')
    a,b=bootstrap(y,[rank,base],val.parent.to_numpy())
    stats=dict(weights=conf['weights'],temperature=t,entropy_median=threshold,calibration=len(cal),
               validation=len(val),macro_f1=m['macro_f1'],top3=m['top3'],rare_top3=hit[rare].mean(),
               visible=visible.mean(),rare_visible=visible[rare].mean(),mean_length=3+2*expand.mean(),
               unknowns=len(u),unsupported_short=int((ue<threshold).sum()),
               by_group={key:dict(total=len(g),short=int((ue[u.category==key]<threshold).sum()))
                         for key,g in u.groupby('category')},
               delta_vs_original_224=(a-b)[0].tolist(),ci95=np.quantile((a-b)[1:],[.025,.975],axis=0).tolist())
    rows=[]
    # Pre-existing median entropy split. Illustrate false confidence and unnecessary expansion.
    for tag,d,entropy,mask in [('unsupported_short',u,ue,ue<threshold),
                               ('known_wrong_short',val,e,~hit&~expand),
                               ('known_correct_expanded',val,e,hit&expand)]:
        selected=d[['annotation_id','species','parent']].assign(entropy=entropy)[mask].sort_values('entropy')
        rows.append(selected.iloc[np.rint(np.arange(1,4)*(len(selected)-1)/4).astype(int)].assign(reason=tag))
    pd.concat(rows).to_csv(folder/'review_cases.csv',index=False)
    (folder/'display.json').write_text(json.dumps(stats,indent=2))
    print(stats)

if __name__=='__main__':study()

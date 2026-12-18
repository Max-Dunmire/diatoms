"""Secondary development comparison with the fixed three-head DINOv2 ensemble."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from calibration import anomaly,temperature
from ensemble import cpu_scores
from probe_calibration import cohorts,read_extra,score_head,analyze
from prepare import sha
from resolution_report import ROOT,OUT,read
from metrics import metrics
from shift import bootstrap


def compare(size):
    folder=ROOT/f'runs/P5-C-{size}-d100v1-s42'
    sets=cohorts()
    cal,val,u=sets
    meta=read(ROOT/f'manifests/active-{size}.json')
    old=Path('reports/convnext-blend')
    cfg=read(old/'config.json')
    assert cfg['labels']==meta['labels']
    labels=pd.Index(cfg['labels'])
    cy=labels.get_indexer(cal.species)
    y=labels.get_indexer(val.species)
    rare=np.array(meta['counts'])[y]<100
    assert min(cy)>=0 and min(y)>=0
    with np.load(old/'confidence/known.npz') as f:
        assert np.array_equal(f['validation_ids'],val.annotation_id)
        ref=f['validation']
    cnn=cpu_scores(folder,sets)
    cx,ux=read_extra('cal',cal),read_extra('unknown',u)
    heads=[Path(p) for p in cfg['heads']]
    weights={p.name:sha(p/'last.pt') for p in heads}
    assert all(cfg['weights'][name]==v for name,v in weights.items())
    dino=[np.mean(part,axis=0) for part in zip(*(score_head(h,cx,ux,val) for h in heads))]
    a=temperature(cnn[0],cy)
    b=cfg['temperatures'][1]
    blend=[(r/a+d/b)*.5 for r,d in zip(cnn,dino)]
    name=f'convnext-{size}-blend'
    weights[folder.name]=sha(folder/'best.pt')
    analyze(folder.name,cnn,sets,weights[folder.name])
    analyze(name,blend,sets,weights)
    cfg.update(temperatures=[a,b,temperature(blend[0],cy)],weights=weights,cnn=str(folder),resolution=size)
    (Path('reports')/name/'config.json').write_text(json.dumps(cfg,indent=2))
    logits=[ref,cnn[1],blend[1]]
    ranks=[np.argsort(-z,axis=1,kind='stable') for z in logits]
    scores=bootstrap(y,ranks,val.parent.to_numpy())
    rows=[]
    for i,(tag,z,rank) in enumerate(zip(['convnext-blend',folder.name,name],logits,ranks)):
        m=metrics(y,z,meta['counts'])
        hit=(rank[:,:3]==y[:,None]).any(1)
        row=dict(model=tag,macro_f1=m['macro_f1'],top1=m['top1'],top3=m['top3'],top5=m['top5'],
                 rare_top3=hit[rare].mean())
        conf=Path('reports')/tag/'confidence'
        info=read(conf/'results.json')
        with np.load(conf/'known.npz') as f:
            t=info['temperature']
            threshold=np.quantile(anomaly(f['calibration'],t)['entropy'],.5,method='higher')
        expand=anomaly(z,t)['entropy']>=threshold
        visible=hit|(expand & (rank[:,3:5]==y[:,None]).any(1))
        unknown=pd.read_csv(conf/'unknown_scores.csv')
        assert np.array_equal(unknown.annotation_id,u.annotation_id)
        row.update(ece=info['scaled']['ece'],visible=visible.mean(),visible_rare=visible[rare].mean(),
                   expanded=expand.mean(),unsupported_short=(unknown.entropy<threshold).sum())
        for j,k in enumerate(['macro_f1','top3']):
            diff=scores[i,:,j]-scores[0,:,j]
            row[k+'_delta']=diff[0]
            row[k+'_lo'],row[k+'_hi']=np.quantile(diff[1:],[.025,.975])
        rows.append(row)
    results=pd.DataFrame(rows)
    results.to_csv(OUT/f'blend-{size}.csv',index=False)
    print(results.round(5).to_string(index=False))


if __name__=='__main__':
    compare(int(sys.argv[1]))

"""Exploratory equal-weight blending after calibration. No test predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from shift import bootstrap, grouped_run
from probe_calibration import cohorts, read_extra, score_head, analyze
from prepare import sha
from calibration import temperature
from metrics import metrics

def cpu_scores(run,sets):
    z=[]
    for tag,df in zip(('cal','val','unknown'),sets):
        with np.load(Path('reports')/run.name/f'{tag}-cpu.npz') as f:
            assert f['weights']==sha(run/'best.pt')
            np.testing.assert_array_equal(f['ids'],df.annotation_id)
            z.append(f['x'])
    return z

def compare(convnext=False):
    name='convnext-blend' if convnext else 'blend'
    classifier='ConvNeXt-Tiny' if convnext else 'ResNet18'
    sets=cohorts()
    cal,val,u=sets
    cfg=json.loads(Path('manifests/parent-train-v1.json').read_text())
    labels=pd.Index(cfg['labels'])
    cy=labels.get_indexer(cal.species)
    y=labels.get_indexer(val.species)
    run=grouped_run('P4-02-d100v1-s42' if convnext else 'P3-06-d100v1-s42')
    r=cpu_scores(run,sets)
    analyze(run.name,r,sets,sha(run/'best.pt'))
    cx=read_extra('cal',cal)
    ux=read_extra('unknown',u)
    paths=[Path('runs')/f'P4-01-cls-mlp-s{i}' for i in [42,43,44]]
    d=[np.mean(x,axis=0) for x in zip(*(score_head(p,cx,ux,val) for p in paths))]
    a,b=temperature(r[0],cy),temperature(d[0],cy)
    mix=[(x/a+z/b)*.5 for x,z in zip(r,d)]
    weights={p.name:sha(p/'last.pt') for p in paths}
    weights[run.name]=sha(run/'best.pt')
    analyze(name,mix,sets,weights)
    preds={classifier:r[1],'DINO-mlp-3':d[1],name:mix[1]}
    ranks=[np.argsort(-x,axis=1,kind='stable') for x in preds.values()]
    scores=bootstrap(y,ranks,val.parent.to_numpy())
    rare=np.asarray(cfg['counts'])[y]<100
    rows=[]
    for i,(model,z) in enumerate(preds.items()):
        m=metrics(y,z,cfg['counts'])
        hits=(ranks[i][:,:3]==y[:,None]).any(1)
        if i==0:base=hits
        row=dict(model=model,**{k:m[k] for k in ('top1','top3','top5','macro_f1')},
                 rare_top3=hits[rare].mean(),rare_recall=m['rare']['recall'],
                 gained=(hits&~base).sum(),lost=(base&~hits).sum())
        for j,key in enumerate(['f1','top3']):
            diff=scores[i,:,j]-scores[0,:,j]
            row[key+'_lo'],row[key+'_hi']=np.quantile(diff[1:],[.025,.975])
        rows.append(row)
    df=pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(f'reports/{name}.csv',index=False)
    out=Path('reports')/name
    t=json.loads((out/'confidence/results.json').read_text())['temperature']
    (out/'config.json').write_text(json.dumps(dict(temperatures=[a,b,t],weights=weights,
        heads=[str(p) for p in paths],cnn=str(run),labels=cfg['labels']),indent=2))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--convnext',action='store_true')
    compare(**vars(parser.parse_args()))

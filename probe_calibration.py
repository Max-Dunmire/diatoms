"""Score development examples only. Cache native-resolution DINO CLS features separately."""
from pathlib import Path
import json
import os
import zipfile
import cv2
import numpy as np
import pandas as pd
import torch
from frozen import encoder,encode,source,REV,GROUPS
from prepare import ARCHIVE,sha
from probe import make_head
from calibration import temperature,calibration,anomaly,curves

def cohorts():
    d=source()
    cal=d.query("grouped=='calibration'")
    val=d.query("grouped=='val'")
    u=pd.read_csv('manifests/unknown-d100-v1.csv')
    u=u[(u.reserve=='development')&u.parent.isin(val.parent)]
    assert not set(cal.parent)&set(val.parent)
    assert not set(u.species)&set(d.species)
    assert not set(cal.parent)&set(d[d.grouped=='train'].parent)
    return cal,val,u

def extract():
    cal,val,u=cohorts()
    os.environ['HF_HUB_OFFLINE']='1'
    net=encoder('cpu')
    root=Path('data/cls-development')
    root.mkdir(exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as z:
        for name,df in [('cal',cal),('unknown',u)]:
            for i in range(0,len(df),128):
                if Path('overnight/STOP').exists():return
                part=df.iloc[i:i+128]
                path=root/f'{name}-{i}.npz'
                if path.exists():continue
                ims=[cv2.imdecode(np.frombuffer(z.read(p),np.uint8),0) for p in part.path]
                x=np.concatenate([encode(net,ims[k:k+32])[:,0] for k in range(0,len(ims),32)])
                tmp=path.with_suffix('.tmp.npz')
                np.savez(tmp,ids=part.annotation_id.to_numpy(),x=x,revision=REV,groups=sha(GROUPS))
                tmp.replace(path)
                print(name,i,flush=True)

def read_extra(name,df):
    parts=[]
    for i in range(0,len(df),128):
        with np.load(f'data/cls-development/{name}-{i}.npz') as f:
            assert f['revision']==REV and f['groups']==sha(GROUPS)
            np.testing.assert_array_equal(f['ids'],df.annotation_id.iloc[i:i+128])
            parts.append(f['x'])
    return np.concatenate(parts)



@torch.inference_mode()
def score_head(run, cal_x, u_x, val):
    ck=torch.load(run/'last.pt',map_location='cpu',weights_only=True)
    cfg=ck['cfg']
    assert cfg['rep']=='cls' and cfg['percent']==100
    assert cfg['code']==sha(Path('probe.py'))
    model=make_head(cfg['head'],101)
    model.load_state_dict(ck['best']['model'])
    def infer(x):
        return model.eval()((torch.from_numpy(x)-ck['mean'])/ck['std'].clamp_min(1e-6)).numpy()
    with np.load(run/'validation.npz') as f:
        np.testing.assert_array_equal(f['specimen'],val.annotation_id)
        np.testing.assert_array_equal(ck['best']['scores'].numpy(),f['logits'])
        return infer(cal_x),f['logits'],infer(u_x)


def analyze(name, scores, cohorts_, weights):
    cal,val,u=cohorts_
    c,z,uz=scores
    meta=json.loads(GROUPS.with_suffix('').with_suffix('.json').read_text())
    labels=pd.Index(meta['labels'])
    y=labels.get_indexer(val.species)
    cy=labels.get_indexer(cal.species)
    assert min(y)>=0 and min(cy)>=0
    t=temperature(c,cy)
    out=Path('reports')/name/'confidence'
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'known.npz',calibration=c,calibration_ids=cal.annotation_id.to_numpy(),
                        validation=z,validation_ids=val.annotation_id.to_numpy())
    info=dict(run=name,weights=weights,temperature=t,bins=15,raw=calibration(z,y,1),
              scaled=calibration(z,y,t),groups={})
    known=anomaly(z,t)
    unknown=anomaly(uz,t)
    cache=json.loads(Path('runs/P4-01-cls-mlp-s42/metrics.json').read_text())['cfg']['cache']
    with np.load(Path('reports/P4-01')/cache/'cls.npz') as ref:
        np.testing.assert_array_equal(ref['specimen'],val.annotation_id)
        known['distance']=1-ref['similarities'][:,0]
    # Same frozen training bank and metric for every classifier.
    distance=pd.read_csv('reports/P3-00-d100v1-s42/confidence/unknown_scores.csv',index_col=0)
    np.testing.assert_array_equal(distance.index,u.annotation_id)
    unknown['distance']=distance.distance.to_numpy()
    correct=z.argmax(1)==y
    for key,g in u.groupby('category'):
        info['groups'][key]=dict(n=len(g),species=g.species.nunique())
        for measure in known:
            vals=curves(known[measure],unknown[measure][u.category==key],correct)
            info['groups'][key][measure]={k:float(vals.pop(k)) for k in ['auroc','ap','prevalence']}
            pd.DataFrame(vals).to_csv(out/f'{key}-{measure}.csv.gz',index=False)
    pd.DataFrame(unknown,index=u.annotation_id).to_csv(out/'unknown_scores.csv')
    (out/'results.json').write_text(json.dumps(info,indent=2))
    from operating_points import screen
    screen(name)
    print(name,t,info['raw']['ece'],info['scaled']['ece'])


def analyze_heads():
    cal,val,u=cohorts()
    cx=read_extra('cal',cal)
    ux=read_extra('unknown',u)
    for head in ('linear','mlp'):
        models=[]
        hashes={}
        for seed in (42,43,44):
            run=Path('runs')/f'P4-01-cls-{head}-s{seed}'
            scores=score_head(run,cx,ux,val)
            hashes[run.name]=sha(run/'last.pt')
            if seed==42:
                analyze(run.name,scores,(cal,val,u),hashes[run.name])
            models.append(scores)
        average=tuple(np.mean(batch,axis=0) for batch in zip(*models))
        analyze(f'P4-01-cls-{head}-ensemble',average,(cal,val,u),hashes)


if __name__=='__main__':
    extract()
    analyze_heads()

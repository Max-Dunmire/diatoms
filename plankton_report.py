"""Recompute matched accuracy and invariance comparisons from verified run exports."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from plankton_fetch import sha
from metrics import metrics
from shift import bootstrap,grouped_run
from evaluate_grouped import inputs,load
from plankton_queue import JOBS
from plankton_extra import JOBS as EXTRA
JOBS=JOBS+EXTRA

ROOT=Path('data/plankton/stage')
OUT=Path('reports/plankton')
RUNS=ROOT/'runs'
OLD={'res':grouped_run('P3-06-d100v1-s42'),'conv':Path('data/baselines/runs/B3-Stable-d100v1-s42'),
     'dino':Path('data/baselines/runs/B2-Full-d100v1-s42')}


def read(path):return json.loads(path.read_text())


def replay(folder):
    import torch
    import plankton_trial as trial
    trial.b.DINO=ROOT/'data/dino'
    model=trial.build(read(folder/'config.json'))
    b=torch.load(folder/'best.pt',weights_only=True,map_location='cpu')
    assert b['config']==read(folder/'config.json')
    assert b['epoch']==read(folder/'validation.json')['epoch']
    model.load_state_dict(b['model'])
    z=trial.p.fixed_scores(model,b['fixed'],b['config'],b['meta'])
    gap=(z-b['scores']).abs()
    return dict(run=folder.name,max_gap=float(gap.max()),
                exceptions=int((~torch.isclose(z,b['scores'],atol=.001,rtol=.001)).sum()),
                identical_top3=int((z.topk(3).indices==b['scores'].topk(3).indices).all(1).sum()))


def audit(folder):
    receipt=read(OUT/(folder.name+'.receipt'))
    assert sha(folder/'SHA256')==receipt['inventory']
    files=read(folder/'SHA256')
    assert all(sha(folder/f)==v for f,v in files.items())
    if 'config.json' in files:
        cfg=read(folder/'config.json')
        assert all(sha(ROOT/f)==v for f,v in cfg['code'].items())
        if 'ssl_sha' in cfg:
            assert cfg['ssl_sha']==sha(RUNS/cfg['ssl']/cfg['file'])
        if 'steps' in cfg:
            h=read(folder/'history.json')
            assert h[-1]['step']==cfg['steps']==sum(r['steps'] for r in h)
            assert cfg['rows']==sha(ROOT/'data/ssl-rows.npy')
            if not cfg['local']:
                assert all(v==read(OUT/(n+'-audit.json')) for n,v in cfg['sources'].items())
            return dict(run=folder.name,method=cfg['method'],steps=cfg['steps'],draws=cfg['draws'],
                        views=2*cfg['draws'],seconds=sum(v['seconds'] for v in h),
                        peak_gib=max(v['peak_bytes'] for v in h)/2**30,last_loss=h[-1]['loss'])


def main(final):
    d,m,y=inputs()
    counts=np.array(m['counts'])
    rare=counts[y]<100
    names=JOBS if final else [k for k in JOBS if (OUT/f'W-{k}.receipt').exists()]
    runs={k:RUNS/('W-'+k) for k in names}
    compute,checks=[],[]
    if final:
        for k in ('life','whoi'):
            assert sha(ROOT/'data'/(k+'.u8'))==read(OUT/(k+'-audit.json'))['sha256']
        table=pd.read_csv(ROOT/'manifests/active.csv.gz')
        assert np.array_equal(np.load(ROOT/'data/ssl-rows.npy'),table.query("split=='train'").index)
        for name,folder in runs.items():
            row=audit(folder)
            if row:compute.append(row)
            elif '-old-' not in name:checks.append(replay(folder))
        pd.DataFrame(compute).to_csv(OUT/'ssl.csv',index=False)
        pd.DataFrame(checks).to_csv(OUT/'replays.csv',index=False)
    runs['res-old-10']=grouped_run('P6A-06-10-d100v1-s42')
    rows,stress,ranks,hits=[],[],{},{}
    idx=np.sort(np.random.default_rng(437).choice(len(d),3072,replace=False))
    for tag,folder in runs.items():
        if tag.endswith('ssl'):continue
        key,stage,pct=tag.split('-')
        base=OLD[key] if stage=='old' and pct=='100' else folder
        if base!=folder:
            orig=read(folder/'original.json')
            assert orig['best']==sha(base/'best.pt') and orig['validation']==sha(base/'validation.npz')==sha(folder/'validation.npz')
        z=load(folder,d,y)
        score=metrics(y,z,counts)
        val=read(base/'validation.json')
        assert all(val[k]==v for k,v in score.items())
        hist=read(base/'history.json')
        assert len(hist)==12 and np.isclose(max(r['f1'] for r in hist),score['macro_f1'])
        if stage!='old':
            cfg=read(folder/'config.json')
            assert cfg['percent']==int(pct) and cfg['stage']==stage and cfg['key']==key
            original=read((OLD[key] if pct=='100' else runs['res-old-10'])/'config.json')
            for param in ('lr','batch','optimizer','epochs','norm','weight_decay','head_lr'):
                assert cfg.get(param)==original.get(param),(tag,param)
        rank=np.argsort(-z,axis=1,kind='stable')
        ranks[tag]=rank
        hit=hits[tag]=(rank[:,:3]==y[:,None]).any(1)
        rows.append(dict(model=key,path=stage,percent=int(pct),name=tag,macro_f1=score['macro_f1'],
                        top1=score['top1'],top3=score['top3'],rare_top3=hit[rare].mean(),epoch=val['epoch'],
                        gpu=read(base/'environment.json')['gpu'],seconds=sum(r['seconds'] for r in hist),
                        skipped=sum(r['skipped'] for r in hist),peak_gib=max(r['peak_bytes'] for r in hist)/2**30))
        if tag=='res-old-10':continue
        with np.load(folder/'robust.npz') as f:
            assert np.array_equal(f['ids'],d.annotation_id.to_numpy()[idx]) and np.array_equal(f['truth'],y[idx])
            assert np.array_equal(f['clean'],z[idx])
            pred=rank[idx,0]
            for view in f.files:
                if view in ('ids','truth'):continue
                r=np.argsort(-f[view],axis=1,kind='stable')
                stress.append(dict(name=tag,view=view,top1=(r[:,0]==y[idx]).mean(),
                    top3=(r[:,:3]==y[idx,None]).any(1).mean(),changed=(r[:,0]!=pred).mean(),
                    lost_correct=((r[:,0]!=y[idx])&(pred==y[idx])).sum(),
                    gained_correct=((r[:,0]==y[idx])&(pred!=y[idx])).sum()))
    results=pd.DataFrame(rows)
    results.to_csv(OUT/'scores.csv',index=False)
    pd.DataFrame(stress).to_csv(OUT/'invariance.csv',index=False)
    print(results[['name','macro_f1','top1','top3','rare_top3','epoch','skipped']].round(4).to_string(index=False))
    samples=dict(zip(ranks,bootstrap(y,list(ranks.values()),d.parent.to_numpy())))
    comps=[]
    for name in ranks:
        key,stage,pct=name.split('-')
        if stage=='old':continue
        for ref in ('direct','old','local','external'):
            ctrl=f'{key}-{ref}-{pct}'
            if ctrl==name or ctrl not in ranks or (ref in ('local','external') and stage!='both'):continue
            delta=samples[name]-samples[ctrl]
            row=dict(model=name,control=ctrl)
            for j,col in enumerate(['f1','top3']):
                row[col]=delta[0,j]
                row[col+'_lo'],row[col+'_hi']=np.quantile(delta[1:,j],[.025,.975])
            a,b=hits[name],hits[ctrl]
            row.update(gained=(a&~b).sum(),lost=(~a&b).sum(),rare_net=int(a[rare].sum())-int(b[rare].sum()))
            comps.append(row)
    pd.DataFrame(comps).to_csv(OUT/'paired.csv',index=False)


if __name__=='__main__':main('--partial' not in sys.argv)

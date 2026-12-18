"""Consolidate parent-disjoint development results and paired comparisons."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluate_grouped import inputs,load
from metrics import metrics
from prepare import sha
from resolution_report import RARE_SELL
from shift import bootstrap,grouped_run,grouped

OUT=Path('reports/baselines')
STAGE=Path('data/baselines')
REF='P5-C-224'
def read(path):
    return json.loads(path.read_text())


def collect():
    df,meta,y=inputs()
    labels=pd.Index(meta['labels'])
    rare=np.asarray(meta['counts'])[y]<100
    common=np.asarray(meta['counts'])[y]>=300
    sell=df.species.isin(RARE_SELL).to_numpy()
    groups=dict(overall=np.ones(len(y),bool),rare=rare,common=common,sellaphora=sell)
    new=read(STAGE/'manifests/active-224.json')
    assert all(new[k]==meta[k] for k in ['labels','counts'])
    assert new['original_manifest']==meta['manifest_sha']
    assert new['manifest_sha']==sha(STAGE/'manifests/active.csv.gz')
    paths=[grouped_run(id+'-d100v1-s42') for id in ('P3-00','P3-06','P4-04','P4-05','P4-02','P4-03a','P4-03b')]
    paths += [Path('data/p5c/runs')/f'P5-C-{s}-d100v1-s42' for s in (160,224)]
    paths += sorted((STAGE/'runs').glob('B*-d100v1-s*'))
    rows,preds,history=[],{},[]
    for path in paths:
        recipe,seed=path.name.split('-d100v1-s')
        cfg=read(path/'config.json')
        size=cfg.get('resolution',96)
        if recipe.startswith('B'):
            log=OUT/(path.name+'.log')
            if not log.exists() or 'Fixed batch reload passed' not in log.read_text():continue
            runner='stable_trial.py' if recipe=='B3-Stable' else 'baseline_trial.py'
            assert sha(STAGE/runner)==cfg['runner_sha']
            assert all(sha(STAGE/k)==v for k,v in cfg['code'].items())
            assert cfg['seed']==int(seed) and cfg['recipe']==recipe and size==224
            if recipe=='B3-CE':recipe=REF
        key=(recipe,int(seed))
        assert key not in preds
        rank=grouped(path,df,meta)
        m=read(path/'validation.json')
        assert m['labels']==list(labels)
        h=pd.DataFrame(read(path/'history.json'))
        assert len(h)==cfg['epochs'] and np.isclose(m['macro_f1'],h.f1.max())
        env=read(path/'environment.json')
        history.append(h.assign(run=path.name))
        row=dict(recipe=recipe,seed=int(seed),run=path.name,size=size,epoch=m['epoch'],
                 trainable=env['trainable'],gpu=env['gpu'],seconds=h.seconds.sum(),
                 peak_gib=h.peak_bytes.max()/2**30,skipped=h.skipped.sum(),
                 macro_f1=m['macro_f1'],top1=m['top1'],top3=m['top3'],top5=m['top5'],
                 rare_f1=m['rare']['macro_f1'],common_f1=m['common']['macro_f1'])
        rows.append(row)
        preds[key]=rank
    for head in ('linear','mlp'):
        for seed in (42,43,44):
            folder=Path(f'runs/P4-01-cls-{head}-s{seed}')
            z=load(folder,df,y)
            m=metrics(y,z,meta['counts'])
            assert read(folder/'metrics.json')['metrics']==m
            recipe='DINO-'+head
            preds[recipe,seed]=np.argsort(-z,axis=1,kind='stable')
            rows.append(dict(recipe=recipe,seed=seed,run=folder.name,size=224,
                             macro_f1=m['macro_f1'],top1=m['top1'],top3=m['top3'],top5=m['top5'],
                             rare_f1=m['rare']['macro_f1'],common_f1=m['common']['macro_f1']))
    hits={k:(rank[:,:3]==y[:,None]).any(1) for k,rank in preds.items()}
    by_class=[]
    for row in rows:
        key=(row['recipe'],row['seed'])
        hit=hits[key]
        for group,mask in groups.items():
            row[group+'_top3']=hit[mask].mean()
            row[group+'_misses']=int((~hit[mask]).sum())
        ref=hits.get((REF,key[1]),hits[REF,42])
        for i,species in enumerate(labels):
            mask=y==i
            by_class.append(dict(run=row['run'],species=species,train=meta['counts'][i],
                                 val=mask.sum(),top3=hit[mask].mean(),misses=(~hit[mask]).sum(),
                                 reference_seed=key[1] if (REF,key[1]) in hits else 42,
                                 gained=(hit & ~ref & mask).sum(),lost=(ref & ~hit & mask).sum()))
    scores=pd.DataFrame(rows)
    scores.to_csv(OUT/'scores.csv',index=False)
    pd.concat(history).to_csv(OUT/'history.csv',index=False)
    pd.DataFrame(by_class).to_csv(OUT/'species.csv',index=False)
    scores.groupby('recipe')[['macro_f1','top1','top3','rare_top3','common_top3','sellaphora_top3']].agg(
        ['count','mean','std']).to_csv(OUT/'seeds.csv')
    samples=dict(zip(preds,bootstrap(y,list(preds.values()),df.parent.to_numpy())))
    pairs=[]
    for (name,seed),s in samples.items():
        controls=[REF]
        if name=='B3-Stable':controls.extend(['B3-Focal','B2-Full'])
        if name=='B2-DeiT':controls.append('P4-03b')
        if name in ('B2-Full','B2-Partial'):controls.extend(['B2-Frozen','DINO-linear'])
        if name=='B2-Full':controls.append('B2-Partial')
        for ctrl in controls:
            if (ctrl,seed) not in samples or name==ctrl:continue
            delta=s-samples[ctrl,seed]
            row=dict(recipe=name,seed=seed,reference=ctrl)
            for i,metric in enumerate(('macro_f1','top3')):
                row[metric]=delta[0,i]
                row[metric+'_lo'],row[metric+'_hi']=np.quantile(delta[1:,i],[.025,.975])
            for group,mask in groups.items():
                a,b=hits[name,seed][mask],hits[ctrl,seed][mask]
                row[group+'_gained']=int((a & ~b).sum())
                row[group+'_lost']=int((b & ~a).sum())
            pairs.append(row)
    pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)
    print(scores[['run','macro_f1','top1','top3','rare_top3','common_top3','sellaphora_misses']].round(4).to_string(index=False))


if __name__=='__main__':
    collect()

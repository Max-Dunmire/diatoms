"""Paired validation analysis for the matched P5-C resolution study."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from bundle import bundle
from evaluate_grouped import inputs
from prepare import sha
from resolution_cache import CONTROL, ROOT
from shift import bootstrap, grouped

OUT = Path('reports/P5-C')
RARE_SELL = ['Sellaphora crassulexigua','Sellaphora raederae','Sellaphora seminulum']


def read(path):
    return json.loads(path.read_text())


def comparison(sizes):
    OUT.mkdir(parents=True,exist_ok=True)
    df,meta,y=inputs()
    parents=df.parent.to_numpy()
    active=pd.read_csv(ROOT/'manifests/active.csv.gz')
    original=pd.read_csv('manifests/parent-train-v1.csv.gz')
    original=original[original.split.isin(['train','val'])]
    assert active.equals(original[active.columns].reset_index(drop=True))
    train_counts=np.array(meta['counts'])[y]
    rare=train_counts<100
    control=read(CONTROL/'config.json')
    names=['macro_f1','top3','rare_top3','sellaphora_top3']
    rows,history,ranks=[],[],[]
    hits={}
    for size in sizes:
        folder=CONTROL if size==96 else ROOT/f'runs/P5-C-{size}-d100v1-s42'
        bundle(folder,True)
        cfg=read(folder/'config.json')
        if size!=96:
            assert cfg['resolution']==size and cfg['runner_sha']==sha(Path('resolution_trial.py'))
            assert all(cfg[k]==v for k,v in control.items() if k!='recipe')
            m=read(ROOT/f'manifests/active-{size}.json')
            assert m['original_manifest']==meta['manifest_sha'] and m['labels']==meta['labels']
            assert m['manifest_sha']==sha(ROOT/'manifests/active.csv.gz')
        env=read(folder/'environment.json')
        h=pd.DataFrame(read(folder/'history.json'))
        assert h.epoch.tolist()==list(range(1,13)) and (h.batches==162).all()
        history.append(h.assign(size=size))
        rank=grouped(folder,df,meta)
        ranks.append(rank)
        hit=(rank[:,:3]==y[:,None]).any(1)
        hits[size]=hit
        metrics=read(folder/'validation.json')
        assert h.loc[h.f1.idxmax(),'epoch']==metrics['epoch']
        rows.append(dict(px=size,epoch=metrics['epoch'],top1=metrics['top1'],top3=metrics['top3'],
            top5=metrics['top5'],macro_f1=metrics['macro_f1'],rare_top3=hit[rare].mean(),
            rare_recall=metrics['rare']['recall'],gpu=env['gpu'],seconds=h.seconds.sum(),
            peak_gib=h.peak_bytes.max()/2**30,latency_ms=metrics['latency_ms'],skipped=h.skipped.sum()))
    scores=bootstrap(y,ranks,parents)
    groups,ids=np.unique(parents,return_inverse=True)
    weights=np.random.default_rng(42).multinomial(len(groups),np.ones(len(groups))/len(groups),size=5000)
    sell=df.species.isin(RARE_SELL).to_numpy()
    def subgroup(mask):
        denom=weights@np.bincount(ids,weights=mask,minlength=len(groups))
        valid=denom>0
        return np.stack([np.r_[h[mask].mean(),
            (weights@np.bincount(ids,weights=h&mask,minlength=len(groups)))[valid]/denom[valid]]
            for h in hits.values()])
    stats=[scores[:,:,0],scores[:,:,1],subgroup(rare),subgroup(sell)]
    comparisons=[]
    for i,sz in enumerate(sizes):
        for j in range(i):
            for key,metric in zip(names,stats):
                delta=metric[i]-metric[j]
                lo,hi=np.quantile(delta[1:],[.025,.975])
                comparisons.append(dict(px=sz,control=sizes[j],metric=key,delta=delta[0],
                                        low=lo,high=hi,draws=len(delta)-1))
    # Secondary reference: deployed blend, stored CPU ConvNeXt logits plus CLS heads.
    root=Path('reports/convnext-blend')
    assert read(root/'config.json')['labels']==meta['labels']
    with np.load(root/'confidence/known.npz') as f:
        assert np.array_equal(f['validation_ids'],df.annotation_id)
        mixed=np.argsort(-f['validation'],axis=1,kind='stable')
    mix_scores=bootstrap(y,[mixed],parents)[0]
    hits['blend']=(mixed[:,:3]==y[:,None]).any(1)
    vs_mix=[]
    for key,metric in zip(names,[np.vstack([stats[0],mix_scores[:,0]]),
                                 np.vstack([stats[1],mix_scores[:,1]]),subgroup(rare),subgroup(sell)]):
        for i,sz in enumerate(sizes):
            delta=metric[i]-metric[-1]
            lo,hi=np.quantile(delta[1:],[.025,.975])
            vs_mix.append(dict(px=sz,metric=key,blend=metric[-1,0],delta=delta[0],low=lo,high=hi))
    pd.DataFrame(vs_mix).to_csv(OUT/'vs_blend.csv',index=False)
    slices={'all':np.ones(len(df),bool),'rare':rare,'mid':(train_counts>=100)&(train_counts<300),
            'common':train_counts>=300,'rare Sellaphora':sell}
    slices.update({species:df.species.eq(species).to_numpy() for species in RARE_SELL})
    long=df[['width','height']].max(axis=1)
    for interval,sub in df.groupby(pd.cut(long,[0,96,224,448,np.inf]),observed=True):
        slices[str(interval)]=df.index.isin(sub.index)
    # Check whether the apparent benefit on native crops >224 px persists
    # within the same species and source. Weight by the smaller cell count.
    matched=[]
    for size in sizes[1:]:
        change=hits[size].astype(int)-hits[96].astype(int)
        cells=df.assign(large=long>224,change=change).groupby(
            ['parent','species','large']).change.agg(['mean','size']).unstack()
        cells=cells.dropna()
        if cells.empty:
            continue
        mass=cells['size'].min(axis=1)
        by_parent=pd.DataFrame(dict(weight=mass,small=mass*cells['mean'][False],
                                    large=mass*cells['mean'][True])).groupby(level=0).sum()
        totals=by_parent.reindex(groups,fill_value=0)
        draws=weights@totals.to_numpy()
        draws=draws[draws[:,0]>0]
        ci=np.quantile((draws[:,2]-draws[:,1])/draws[:,0],[.025,.975])
        small=totals.small.sum()/totals.weight.sum()
        big=totals.large.sum()/totals.weight.sum()
        matched.append(dict(px=size,cells=len(cells),parents=len(by_parent),
                            species=cells.index.get_level_values(1).nunique(),
                            weight=mass.sum(),small_gain=small,large_gain=big,
                            difference=big-small,low=ci[0],high=ci[1]))
    pd.DataFrame(matched).to_csv(OUT/'matched_geometry.csv',index=False)
    strata=[]
    for key,mask in slices.items():
        for size,hit in hits.items():
            strata.append(dict(group=key,px=size,n=mask.sum(),parents=len(set(parents[mask])),
                top3=hit[mask].mean(),misses=(~hit&mask).sum(),recovered=(hit&~hits[96]&mask).sum(),
                lost=(~hit&hits[96]&mask).sum()))
    for name,frame in [('scores',pd.DataFrame(rows)),('paired',pd.DataFrame(comparisons)),
                       ('history',pd.concat(history)),('strata',pd.DataFrame(strata))]:
        frame.to_csv(OUT/(name+'.csv'),index=False)
        if name in ('scores','paired'): print(frame.round(5).to_string(index=False))


if __name__=='__main__':
    import sys
    comparison([96]+[int(x) for x in sys.argv[1:]])

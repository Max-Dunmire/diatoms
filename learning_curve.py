"""Prepare grouped low-label runs. Reuse P3-00 and P3-06 for 100%."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import phase2
from grouped import DATA, INFO
from prepare import CACHE, sha

NESTED = Path('manifests/parent-nested42.csv')
LEVELS = ['1','5','10','25','50','100']


def subset(d, nested, pct):
    train = d[d.split=='train']
    assert d.annotation_id.is_unique and nested.annotation_id.is_unique
    assert set(train.annotation_id) == set(nested.annotation_id)
    selected = nested.set_index('annotation_id').loc[train.annotation_id]
    assert np.array_equal(selected.species,train.species)
    flags = selected[LEVELS].to_numpy()
    assert np.isin(flags,[0,1]).all() and (flags[:,1:]>=flags[:,:-1]).all()
    assert flags[:,-1].all()
    result = d.copy()
    result.loc[train.index[selected[pct].to_numpy()==0],['split','subset']] = 'excluded'
    assert set(result.query("split=='train'").species) == set(train.species)
    return result


def prepare():
    meta = json.loads(INFO.read_text())
    assert sha(DATA)==meta['manifest_sha'] and sha(CACHE)==meta['cache_sha']
    d = pd.read_csv(DATA,keep_default_na=False)
    nested = pd.read_csv(NESTED)
    x = np.load(CACHE,mmap_mode='r')
    assert len(x)==len(d)
    rows = []
    for pct in ['10','100','1','5','25','50']:
        if phase2.STOP.exists():
            return
        s = subset(d,nested,pct)
        train = s[s.split=='train']
        hist = sum(np.bincount(x[i].ravel(),minlength=256)
                   for i in np.array_split(train.index.to_numpy(),100))
        v = np.arange(256)/255
        mean = np.average(v,weights=hist)
        std = np.sqrt(hist @ ((v-mean)**2)/(hist.sum()-1))
        counts = train.species.value_counts().loc[meta['labels']].tolist()
        steps = (len(train)+255)//256
        rows.append(dict(percent=pct,n=len(train),min_count=min(counts),steps=12*steps,
                         mean=mean,std=std,additional_unlabeled=0))
        if pct=='100':
            assert counts==meta['counts']
            np.testing.assert_allclose([mean,std],[meta['mean'],meta['std']],atol=1e-12,rtol=0)
            continue
        table, info = paths(pct)
        s[['split','annotation_id','image_id','species','parent']].to_csv(
            table,index=False,compression=dict(method='gzip',mtime=0))
        digest = sha(table)
        info.write_text(json.dumps(dict(meta,mean=mean,std=std,counts=counts,
            full_counts=meta['counts'],manifest_sha=digest,split_sha=digest,
            nested_sha=sha(NESTED),percent=pct),indent=2))
    report = pd.DataFrame(rows)
    report.to_csv('reports/P6-A-design.csv',index=False)
    print(report.to_string(index=False))


def paths(pct):
    base = Path(f'manifests/curve-{pct}')
    return base.with_suffix('.csv.gz'), base.with_suffix('.json')


def main():
    if sys.argv[1:]==['prepare']:
        return prepare()
    if sys.argv[1] not in ('train','verify','validate','smoke'):
        raise ValueError('Development runs only')
    recipe = sys.argv[sys.argv.index('--recipe')+1]
    _,family,pct = recipe.split('-')
    assert recipe==f'P6A-{family}-{pct}' and family in ('00','06') and pct in LEVELS[:-1]
    phase2.TABLE,phase2.META = paths(pct)
    phase2.RECIPES = {'P2-00':phase2.RECIPES['P2-00'],recipe:dict(
        phase2.RECIPES['P2-'+family],curve_sha=sha(Path(__file__)),
        subset_sha=sha(phase2.META))}
    # Keep frequency bins constant across budgets, independent of loss weights.
    counts = json.loads(phase2.META.read_text())["full_counts"]
    from metrics import metrics
    phase2.metrics = lambda y, z, _: metrics(y, z, counts)
    phase2.main()


if __name__=='__main__':
    main()

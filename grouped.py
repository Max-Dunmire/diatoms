"""P3 training metadata. Original cache order is unchanged."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import phase2
from prepare import TABLE,META,sha

DATA=Path('manifests/parent-train-v1.csv.gz')
INFO=Path('manifests/parent-train-v1.json')

def prepare():
    d=pd.read_csv(TABLE,keep_default_na=False)
    g=pd.read_csv('manifests/parent-v1.csv')
    m=json.loads(META.read_text())
    summary=json.loads(Path('reports/partitions.json').read_text())
    assert sha(Path('manifests/parent-v1.csv'))==summary['sha256']
    assert d.annotation_id.equals(g.annotation_id)
    d['parent']=g.parent
    d['official']=d.split
    d['split']=g.grouped
    # Reserve entire parents before validation, preserving model selection coverage.
    c=pd.crosstab(d.parent[d.split=='val'],d.species)
    rng=np.random.default_rng(42)
    best=-1
    for _ in range(4000):
        ids=rng.choice(len(c),12,replace=False)
        reserve=c.values[ids].sum(0)
        if (reserve>=c.values.sum(0)).any():continue
        score=(reserve>0).sum()-abs(reserve.sum()-len(d[d.split=='val'])*.2)/100
        if score>best:
            best=score
            parents=c.index[ids]
    d.loc[d.parent.isin(parents),'split']='calibration'
    assert d.groupby('parent').split.nunique().max()==1
    assert d.groupby('image_id').split.nunique().max()==1
    assert d[d.split=='val'].species.nunique()==101
    # Override both copies to avoid accidental reliance on original subset names.
    d['subset']=d.split
    d.to_csv(DATA,index=False,compression=dict(method='gzip',mtime=0))
    m.update(mean=summary['mean'],std=summary['std'],manifest_sha=sha(DATA),
        split_sha=sha(DATA),protocol='parent-v1-cal12',
        counts=d[d.split=='train'].species.value_counts().loc[m['labels']].tolist())
    INFO.write_text(json.dumps(m,indent=2))
    table=d.groupby('split').agg(rows=('species','size'),parents=('parent','nunique'),species=('species','nunique'))
    print(table,sha(DATA))
    table.to_csv('reports/grouped.csv')

def run():
    import sys
    recipe=sys.argv[sys.argv.index('--recipe')+1]
    assert recipe in ('P3-00','P3-06')
    assert sys.argv[1] in ('train','validate','verify','infer')
    phase2.TABLE=DATA
    phase2.META=INFO
    phase2.RECIPES[recipe]=dict(phase2.RECIPES[recipe.replace('P3','P2')],grouped_sha=sha(Path(__file__)))
    phase2.main()

if __name__=='__main__':
    import sys
    if sys.argv[1:] == ['prepare']:
        prepare()
    else:
        run()

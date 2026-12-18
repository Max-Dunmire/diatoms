"""Summarize verified frozen DINOv2 heads on the same 48 validation parents."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from metrics import metrics
from shift import bootstrap
from prepare import sha

def report():
    val=pd.read_csv('manifests/parent-train-v1.csv.gz').query("split=='val'")
    meta=json.loads(Path('manifests/parent-train-v1.json').read_text())
    y=pd.Index(meta['labels']).get_indexer(val.species)
    rows=[]
    for p in sorted(Path('runs').glob('P4-01-*/metrics.json')):
        obj=json.loads(p.read_text())
        c=obj['cfg']
        assert c['code']==sha(Path('probe.py'))
        assert len(obj['history'])==12
        with np.load(p.parent/'validation.npz') as f:
            np.testing.assert_array_equal(f['specimen'],val.annotation_id)
            np.testing.assert_array_equal(f['truth'],y)
            m=metrics(y,f['logits'],meta['counts'])
            assert m==obj['metrics']
        rows.append({**{k:c[k] for k in ('rep','head','percent','train_count','seed')},
                     'epoch':obj['selected'],'rare_recall':m['rare']['recall'],
                     **{k:m[k] for k in ('top1','top3','top5','macro_f1','balanced_accuracy')}})
    df=pd.DataFrame(rows)
    df.to_csv('reports/probes.csv',index=False)
    curves=df[df.rep=='cls'].groupby(['head','percent','train_count'])
    summary=curves.agg(seeds=('seed','size'),F1=('macro_f1','mean'),sd=('macro_f1','std'),
                       top3=('top3','mean'),rare_recall=('rare_recall','mean'))
    summary.to_csv('reports/probe-curves.csv')
    print(summary)
    return df

if __name__=='__main__':
    report()

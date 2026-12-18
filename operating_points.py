"""Exploratory thresholds derived solely from the known calibration partition."""
import json
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from calibration import anomaly
from frozen import source


def screen(run):
    folder = Path('reports')/run/'confidence'
    meta = json.loads((folder/'results.json').read_text())
    d = source()
    val = d.query("grouped=='val'")
    cal = d.query("grouped=='calibration'")
    labels = pd.Index(json.loads(Path('manifests/parent-train-v1.json').read_text())['labels'])
    y = labels.get_indexer(val.species)
    with np.load(folder/'known.npz') as f:
        assert np.array_equal(cal.annotation_id,f['calibration_ids'])
        assert np.array_equal(val.annotation_id,f['validation_ids'])
        base = anomaly(f['calibration'],meta['temperature'])
        scores = anomaly(f['validation'],meta['temperature'])
        ranks = np.argsort(-f['validation'],axis=1)
    unknown = pd.read_csv(folder/'unknown_scores.csv',index_col=0)
    u = pd.read_csv('manifests/unknown-d100-v1.csv')
    dev = u[(u.reserve=='development') & u.parent.isin(val.parent)]
    assert np.array_equal(unknown.index,dev.annotation_id)
    rows = []
    for key,x in base.items():
        for level in (.5,.75,.9,.95):
            t = np.quantile(x,level,method='higher')
            keep = scores[key]<t
            row = dict(score=key,calibration_quantile=level,threshold=t,
                       known_reject=1-keep.mean(),accepted=keep.sum(),
                       top1_error=(ranks[keep,0]!=y[keep]).mean(),
                       top3_error=(ranks[keep,:3]!=y[keep,None]).all(1).mean())
            for cat,g in dev.groupby('category'):
                row[cat+'_accept'] = (unknown.loc[g.annotation_id,key]<t).mean()
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(folder/'exploratory.csv',index=False)
    print(frame.to_string(index=False))


if __name__=='__main__':
    screen(sys.argv[1])

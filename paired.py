"""Compare saved grouped predictions without fitting or mixing scores."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from shift import bootstrap, grouped, grouped_run


def align(f, d, y):
    ids = pd.Index(f['specimen'])
    ix = ids.get_indexer(d.annotation_id)
    if len(ids) != len(y) or min(ix) < 0 or not np.array_equal(f['truth'][ix], y):
        raise ValueError('Mismatched grouped validation records')
    return ix


def compare(root):
    d = pd.read_csv('manifests/parent-train-v1.csv.gz').query("split=='val'")
    meta = json.loads(Path('manifests/parent-train-v1.json').read_text())
    y = pd.Index(meta['labels']).get_indexer(d.species)
    ranks = {'P3-00': grouped(Path('runs/P3-00-d100v1-s42'), d, meta)}
    winner = grouped_run('P3-06-d100v1-s42')
    if (winner/'validation.json').exists():
        ranks['P3-06'] = grouped(winner, d, meta)
    with np.load(root/'cls.npz') as f:
        ix = align(f, d, y)
        for key in ['centroid','k1','k5','k15']:
            ranks[key] = np.argsort(-f[key][ix], axis=1, kind='stable')
    for head in ['linear','mlp']:
        run = Path(f'runs/P4-01-cls-{head}-s42')
        if (run/'metrics.json').exists():
            record = json.loads((run/'metrics.json').read_text())
            if len(record['history']) == 12 and record['cfg']['cache'] == root.name:
                with np.load(run/'validation.npz') as f:
                    ranks[head] = np.argsort(-f['logits'][align(f,d,y)], axis=1, kind='stable')
    scores = bootstrap(y, ranks.values(), d.parent.to_numpy(), k=len(meta['labels']))
    rows = []
    for i, (name, rank) in enumerate(ranks.items()):
        hit = (rank[:,:3] == y[:,None]).any(1)
        if i == 0:
            baseline = hit
        row = dict(model=name, parents=d.parent.nunique(), n=len(y),
                   recovered=int((hit & ~baseline).sum()),lost=int((~hit & baseline).sum()))
        for j, key in enumerate(['macro_f1','top3']):
            delta = scores[i,:,j] - scores[0,:,j]
            row[key] = scores[i,0,j]
            row[key+'_delta'] = delta[0]
            row[key+'_lo'], row[key+'_hi'] = np.quantile(delta[1:], [.025,.975])
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(root/'paired.csv',index=False)
    print(frame.to_string(index=False))


if __name__ == '__main__':
    compare(Path(sys.argv[1]))

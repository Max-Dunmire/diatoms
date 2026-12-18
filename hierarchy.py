"""Audit supplied development mappings and score provisional marginal predictions."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from calibration import probability
from prepare import sha


def mapping(train, val, labels):
    fields = ['genus','type']
    if train[fields].isna().any().any() or (train.groupby('species')[fields].nunique()!=1).any().any():
        raise ValueError('Training labels missing or inconsistent')
    table = train.drop_duplicates('species').set_index('species').loc[labels,fields].copy()
    if not np.array_equal(table.loc[val.species,fields],val[fields]):
        raise ValueError('Development mappings disagree')
    table['prefix'] = labels.str.split().str[0]
    table['review'] = table.genus!=table.prefix
    table['training'] = train.species.value_counts()
    table['validation'] = val.species.value_counts()
    return table


def marginal(p, y, names):
    idx, classes = pd.factorize(names,sort=True)
    weights = np.eye(len(classes))[idx]
    summed = p @ weights
    np.testing.assert_allclose(summed.sum(1),1)
    pred = p.argmax(1)
    first = idx[pred]
    true = idx[y]
    vote = summed.argmax(1)
    wrong = pred!=y
    return dict(groups=len(classes),first_accuracy=float((first==true).mean()),
                summed_accuracy=float((vote==true).mean()),changed=int((first!=vote).sum()),
                recovered=int(((first!=true)&(vote==true)).sum()),
                lost=int(((first==true)&(vote!=true)).sum()),
                species_errors=int(wrong.sum()),within=int((wrong&(first==true)).sum()))


def analyze(name):
    d = pd.read_csv('manifests/parent-train-v1.csv.gz')
    train,val = d.query("split=='train'"),d.query("split=='val'")
    labels = pd.Index(json.loads(Path('manifests/parent-train-v1.json').read_text())['labels'])
    table = mapping(train,val,labels)
    root = Path('reports')/name
    folder = root/'confidence'
    calibration = json.loads((folder/'results.json').read_text())
    assert calibration['weights']==sha(Path('runs')/name/'best.pt')
    with np.load(folder/'known.npz') as f:
        assert np.array_equal(f['validation_ids'],val.annotation_id)
        y = labels.get_indexer(val.species)
        p = probability(f['validation'],calibration['temperature'])
    result = {key:marginal(p,y,table[key]) for key in ['genus','prefix','type']}
    table.to_csv(root/'hierarchy.csv',index_label='species')
    (root/'hierarchy.json').write_text(json.dumps(result,indent=2))
    print(table[table.review],result)


if __name__=='__main__':
    analyze(sys.argv[1])

"""Compare the two frozen gallery rules with identical labeled examples."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from retrieval import read,votes
from metrics import metrics


def compare(root):
    train,val,x,v = read(root)
    folder = Path('reports/P4-01')/root.name
    sub = pd.read_csv('manifests/parent-nested42.csv').set_index('annotation_id').loc[train.annotation_id]
    assert np.array_equal(sub.species,train.species)
    labels = pd.Index(sorted(train.species.unique()))
    a,y = labels.get_indexer(train.species),labels.get_indexer(val.species)
    normalize = torch.nn.functional.normalize
    bank = normalize(torch.from_numpy(x[:,0]))
    q = normalize(torch.from_numpy(v[:,0]))
    prev = np.zeros(len(train),bool)
    rows = []
    for pct in (1,5,10,25,50,100):
        keep = sub[str(pct)].to_numpy()==1
        assert np.all(keep[prev])
        prev = keep
        b = bank[keep]
        centers = normalize(torch.stack([b[a[keep]==i].mean(0) for i in range(len(labels))]))
        cos = (q@centers.T).numpy()
        hits = []
        for batch in q.split(256):
            if Path('overnight/STOP').exists():
                raise SystemExit()
            hits.append((batch@b.T).topk(15).indices)
        nearest = torch.cat(hits).numpy()
        scores = votes(nearest,a[keep],len(labels),5)+cos*1e-7
        m = metrics(y,scores,np.bincount(a))
        rows.append(dict(pct=pct,examples=int(keep.sum()),macro_f1=m['macro_f1'],
                         top3=m['top3'],rare=m['rare']['recall']))
    tab = pd.DataFrame(rows)
    ref = pd.read_csv(folder/'nested.csv')
    np.testing.assert_array_equal(tab.examples,ref.examples)
    tab.to_csv(folder/'nested-k5.csv',index=False)
    fig,axes = plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    for ax,key,title in zip(axes,['macro_f1','top3','rare'],['Macro F1','Top 3','Rare recall']):
        for data,name,color in [(ref,'Centroid','#9d4912'),(tab,'5 neighbors','#006c71')]:
            ax.plot(data.examples,data[key]*100,'o-',label=name,color=color)
        ax.set(xscale='log',xlabel='Labeled crops',ylabel=title+' (%)')
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle('Frozen DINOv2 CLS  /  Grouped validation  /  Subset seed 42')
    fig.savefig(folder/'nested.png',dpi=140)
    print(tab)


if __name__=='__main__':
    compare(Path(sys.argv[1]))

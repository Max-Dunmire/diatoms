"""P6-C development episodes. Frozen external encoder, no adaptation."""
from pathlib import Path
import hashlib
import json
import zipfile
import cv2
import numpy as np
import pandas as pd
from frozen import ARCHIVE, GROUPS, REV, encode, encoder, source, sha

OUT = Path('reports/P6-C-dev-s42')
U = Path('manifests/unknown-d100-v1.csv')


def eligible():
    d = source()
    u = pd.read_csv(U).query("reserve=='development'").copy()
    assert not set(d.species) & set(u.species)
    assert d.groupby('parent').grouped.nunique().max() == 1
    u['split'] = u.parent.map(d.set_index('parent').grouped.to_dict())
    u = u[u.split.isin(['train','val'])]
    counts = pd.crosstab(u.species, u.split)
    names = counts.query('train>=10 and val>=1').index
    a = u[u.species.isin(names)].reset_index(drop=True)
    assert a.annotation_id.is_unique and a.pixel_sha256.is_unique
    for key in ['image_id','parent']:
        assert a.groupby(key).split.nunique().max() == 1
    return a


def features(a):
    OUT.mkdir(exist_ok=True)
    key = hashlib.sha256((REV+sha(Path('frozen.py'))+sha(U)+sha(GROUPS)).encode()).hexdigest()
    folder = Path('data/episodes')/key
    folder.mkdir(parents=True, exist_ok=True)
    net = None
    chunks = []
    with zipfile.ZipFile(ARCHIVE) as z:
        for start in range(0,len(a),32):
            if Path('overnight/STOP').exists():
                raise SystemExit()
            part = a.iloc[start:start+32]
            dest = folder/f'{start}.npz'
            if not dest.exists():
                if net is None:
                    net = encoder('cpu')
                ims = [cv2.imdecode(np.frombuffer(z.read(p),np.uint8),0) for p in part.path]
                assert all(hashlib.sha256(im.tobytes()).hexdigest()==h
                           for im,h in zip(ims,part.pixel_sha256))
                tmp = dest.with_suffix('.tmp.npz')
                np.savez(tmp,x=encode(net,ims)[:,0],ids=part.annotation_id.to_numpy())
                tmp.replace(dest)
            with np.load(dest) as f:
                assert np.array_equal(f['ids'],part.annotation_id)
                chunks.append(f['x'])
    x = np.vstack(chunks)
    assert x.shape==(len(a),384) and np.isfinite(x).all()
    return x/np.linalg.norm(x,axis=1,keepdims=True)


def normalize(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def similarities(q,bank):
    # [class, shot, dimension], rank distinct labels even for nearest neighbor.
    return {'centroid':q@normalize(bank.mean(1)).T,
            'nearest':(q@bank.reshape(-1,bank.shape[-1]).T).reshape(len(q),len(bank),-1).max(2)}


def sample(a,rng):
    names = rng.choice(sorted(a.species.unique()),10,replace=False)
    support,query = [],[]
    for name in names:
        g = a[a.species==name]
        support.append(rng.choice(g.index[g.split=='train'],10,replace=False))
        query.append(rng.choice(g.index[g.split=='val']))
    return np.array(support),np.array(query)


def evaluate(a,x,root):
    from retrieval import read
    train,_,t,_ = read(root)
    labels = sorted(train.species.unique())
    assert len(labels)==101 and set(labels).isdisjoint(a.species)
    bank = normalize(t[:,0])
    centers = normalize(np.stack([bank[train.species==s].mean(0) for s in labels]))
    rng = np.random.default_rng(42)
    records,draws = [],[]
    ids = a.annotation_id.to_numpy()
    for i in range(500):
        if Path('overnight/STOP').exists():
            raise SystemExit()
        support,query = sample(a,rng)
        draws.append(ids[np.column_stack([query,support])])
        q = x[query]
        # Append just the first novel class to the original centroid gallery.
        known = q[0]@centers.T
        for k in [1,5,10]:
            for method,scores in similarities(q,x[support[:,:k]]).items():
                order = np.argsort(-scores,axis=1,kind='stable')
                rank = 1+np.argmax(order==np.arange(10)[:,None],axis=1)
                records.append((i,k,method,10,(rank==1).mean(),(rank<=3).mean()))
                if method=='centroid':
                    r = 1+int(np.sum(known>=scores[0,0]))
                    records.append((i,k,'add_one',102,float(r==1),float(r<=3)))
    np.save(OUT/'draws.npy',draws)
    a[['annotation_id','species','parent','split']].to_csv(OUT/'pool.csv',index=False)
    df = pd.DataFrame(records,columns='episode shot method ways top1 top3'.split())
    df.to_csv(OUT/'episodes.csv',index=False)
    summary = df.groupby(['ways','method','shot'])[['top1','top3']].agg(['mean','std'])
    summary.to_csv(OUT/'summary.csv')
    print(summary)


if __name__=='__main__':
    import sys
    a = eligible()
    evaluate(a,features(a),Path(sys.argv[1]))

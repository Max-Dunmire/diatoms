"""Grouped validation review with training examples, preserving labels."""
from pathlib import Path
import json
import cv2
import numpy as np
import pandas as pd
from retrieval import read
from shift import bootstrap, grouped_run
from prepare import CACHE

def review(root):
    train,val,x,v=read(root)
    key=Path('reports/P4-01')/root.name
    labels=pd.Index(sorted(train.species.unique()))
    a,y=labels.get_indexer(train.species),labels.get_indexer(val.species)
    with np.load(key/'cls.npz') as z:
        assert np.array_equal(z['specimen'],val.annotation_id)
        assert np.isin(z['references'],train.annotation_id).all()
        cls=np.argsort(-z['k5'],axis=1,kind='stable')
        nearest=z['references'][:,0]
    x=x[:,0]
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    pixels=np.load(CACHE,mmap_mode='r')
    for run in ['P3-00-d100v1-s42','P3-06-d100v1-s42']:
        path=grouped_run(run)/'validation.npz'
        if not path.exists():
            continue
        out=Path('reports')/run
        out.mkdir(exist_ok=True)
        with np.load(path) as z:
            assert np.array_equal(z['specimen'],val.annotation_id)
            rank=np.argsort(-z['logits'],axis=1,kind='stable')
        base,knn=bootstrap(y,[rank,cls],val.parent.to_numpy())
        delta=knn-base
        summary={'order':['macro_f1','top3'],'k5_minus_model':delta[0].tolist(),
                 'parent_ci95':np.quantile(delta[1:],[.025,.975],axis=0).tolist()}
        print(summary)
        (out/'retrieval_delta.json').write_text(json.dumps(summary,indent=2))
        pred=rank[:,0]
        counts=pd.crosstab(y,pred).reindex(index=range(len(labels)),columns=range(len(labels)),fill_value=0).to_numpy()
        rows=[]
        for same in [True,False]:
            for u,t in zip(*np.unravel_index(np.argsort(-counts.ravel()),counts.shape)):
                if u==t or (labels[u].split()[0]==labels[t].split()[0])!=same: continue
                if sum(r['within_genus']==same for r in rows)>=4:break
                ids=np.where((y==u)&(pred==t))[0]
                if not len(ids):continue
                i=ids[0]
                sim=x@v[i,0]
                def closest(j):
                    return int(train.annotation_id.iloc[np.where(a==j,sim,-np.inf).argmax()])
                rows.append(dict(query=int(val.annotation_id.iloc[i]),truth=labels[u],predicted=labels[t],
                        count=counts[u,t],within_genus=same,true_neighbor=closest(u),pred_neighbor=closest(t),
                        nearest=nearest[i]))
        frame=pd.DataFrame(rows)
        frame.to_csv(out/'gallery.csv',index=False)
        indices=pd.concat([train,val]).reset_index().set_index('annotation_id')['index']
        imgs=np.vstack([np.hstack([pixels[indices[k]] for k in keys]) for keys in
                frame[['query','true_neighbor','pred_neighbor','nearest']].to_numpy()])
        cv2.imwrite(str(out/'gallery.png'),imgs)
if __name__=='__main__':
    import sys
    review(Path(sys.argv[1]))

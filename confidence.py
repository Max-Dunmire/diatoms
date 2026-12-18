"""Exploratory grouped reference analysis, with separate calibration parents."""
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
import cv2
import torch
from calibration import anomaly,calibration,temperature,curves
from prepare import CACHE,ARCHIVE,resize,sha
from phase2 import predict,load_best
from frozen import encoder,encode,source
from preview import index

def analyze(run,root):
    net,best=load_best(run,'cpu')
    assert best['meta']['protocol']=='parent-v1-cal12'
    d=source()
    cal=d.query("grouped=='calibration'")
    val=d.query("grouped=='val'")
    u=pd.read_csv('manifests/unknown-d100-v1.csv')
    u=u[(u.reserve=='development')&u.parent.isin(val.parent)]
    assert set(u.parent).isdisjoint(cal.parent)
    assert set(u.species).isdisjoint(d.species)
    out=Path('reports')/run.name/'confidence'
    out.mkdir(exist_ok=True,parents=True)
    labels=pd.Index(best['meta']['labels'])
    y=labels.get_indexer(val.species)
    x=np.load(CACHE,mmap_mode='r')
    def infer(arr):
        return predict(net,torch.from_numpy(arr)[:,None],best['config'],best['meta']).numpy()
    def check():
        if Path('overnight/STOP').exists():
            raise SystemExit()
    def score(rows):
        pieces=[]
        for piece in np.array_split(rows, (len(rows)+255)//256):
            check()
            pieces.append(infer(x[piece]))
        return np.vstack(pieces)
    c=score(cal.index.to_numpy())
    temp=temperature(c,labels.get_indexer(cal.species))
    print('temperature',temp,flush=True)
    z=score(val.index.to_numpy())
    np.savez_compressed(out/'known.npz',calibration=c,calibration_ids=cal.annotation_id.to_numpy(),
            validation=z,validation_ids=val.annotation_id.to_numpy())
    result=dict(run=run.name,weights=sha(run/'best.pt'),temperature=temp,bins=15,
                raw=calibration(z,y,1),scaled=calibration(z,y,temp),groups={})
    (out/'calibration.json').write_text(json.dumps(result,indent=2))
    check()
    with zipfile.ZipFile(ARCHIVE) as archive:
        imgs=[cv2.imdecode(np.frombuffer(archive.read(p),np.uint8),0) for p in u.path]
    uz=infer(np.stack([resize(im) for im in imgs]))
    known=anomaly(z,temp)
    unknown=anomaly(uz,temp)
    _,bank=index(root)
    with np.load(Path('reports/P4-01')/root.name/'cls.npz') as f:
        assert np.array_equal(f['specimen'],val.annotation_id)
        known['distance']=1-f['similarities'][:,0]
    din=encoder('cpu')
    distance=[]
    for i in range(0,len(imgs),32):
        check()
        feat=torch.from_numpy(encode(din,imgs[i:i+32])[:,0])
        distance.extend((1-(torch.nn.functional.normalize(feat)@bank.T).amax(1)).tolist())
    unknown['distance']=np.array(distance)
    correct=z.argmax(1)==y
    for group,g in u.groupby('category'):
        result['groups'][group]=dict(n=len(g),species=g.species.nunique())
        for key in known:
            m=curves(known[key],unknown[key][u.category==group],correct)
            result['groups'][group][key]={k:float(m.pop(k)) for k in ['auroc','ap','prevalence']}
            pd.DataFrame(m).to_csv(out/f'{group}-{key}.csv.gz',index=False)
    pd.DataFrame(unknown,index=u.annotation_id).to_csv(out/'unknown_scores.csv')
    (out/'results.json').write_text(json.dumps(result,indent=2))
    print(result['groups'])
if __name__=='__main__':
    import sys
    analyze(Path(sys.argv[1]),Path(sys.argv[2]))

"""Candidate cross-source repeated views by contrast-normalized thumbnail similarity."""
import cv2
import numpy as np
import pandas as pd
from prepare import CACHE,TABLE

def main():
    x=np.load(CACHE,mmap_mode='r')
    d=pd.read_csv(TABLE)
    groups=pd.read_csv('manifests/parent-v1.csv')
    assert groups.annotation_id.equals(d.annotation_id)
    src=d.image_id.to_numpy()
    thumb=np.stack([cv2.resize(p.clip(140,255),(16,16),interpolation=cv2.INTER_AREA) for p in x]).reshape(len(x),-1).astype('float32')
    thumb-=thumb.mean(1,keepdims=True)
    thumb/=np.maximum(np.linalg.norm(thumb,axis=1,keepdims=True),1e-5)
    pairs=[]
    for i in range(0,len(x),256):
        if __import__('pathlib').Path('overnight/STOP').exists():return
        a=thumb[i:i+256]@thumb[i:].T
        a[src[i:i+256,None]==src[None,i:]]=-1
        for p,q in zip(*np.where(a>.985)):
            if p<q:
                pairs.append((i+p,i+q,a[p,q]))
    out=pd.DataFrame(pairs,columns=['p','q','corr']).sort_values('corr',ascending=False)
    out['cross_parent']=groups.parent.values[out.p.astype(int)]!=groups.parent.values[out.q.astype(int)]
    out['cross_split']=groups.grouped.values[out.p.astype(int)]!=groups.grouped.values[out.q.astype(int)]
    out.to_csv('reports/views.csv',index=False)
    print(len(out),out.cross_parent.sum(),out.cross_split.sum())
    ids=out[['p','q']].astype(int).values
    train=ids[((groups.grouped.to_numpy()[ids]=='train')&(d.split.to_numpy()[ids]!='test')).all(1)]
    if len(train):
        cv2.imwrite('reports/views.png',np.vstack([np.hstack(x[p]) for p in train[:8]]))
if __name__=='__main__':
    main()

def verify():
    # Test candidate matches at crop resolution after replacing black scanner borders.
    p=pd.read_csv('reports/views.csv')
    x=np.load(CACHE,mmap_mode='r')
    d=pd.read_csv(TABLE)
    checks=[]
    for i,j in zip(p.p,p.q):
        a,b=x[[i,j]].copy()
        for im in (a,b):
            im[im<120]=np.median(im)
        checks.append(float(np.corrcoef(a.ravel(),b.ravel())[0,1]))
    p['corrected_corr']=checks
    p['id1']=d.annotation_id.to_numpy()[p.p]
    p['id2']=d.annotation_id.to_numpy()[p.q]
    p.to_csv('reports/views.csv',index=False)
    print(p.groupby('cross_split').corrected_corr.max())

if __name__=='__main__':
    verify()

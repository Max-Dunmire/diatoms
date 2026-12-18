"""Screen bounding boxes in the same image. Chunk offsets are unknown."""
import cv2
import numpy as np
import pandas as pd
from prepare import TABLE,CACHE

def screen():
    d=pd.read_csv(TABLE)
    x=np.load(CACHE,mmap_mode='r')
    rows=[]
    for _,a in d.groupby('image_id'):
        l,t,r,b=a[['bbox_x0','bbox_y0','bbox_x1','bbox_y1']].to_numpy().T.astype(float)
        area=(r-l)*(b-t)
        assert (area>0).all()
        i,j=np.triu_indices(len(a),1)
        inter=np.maximum(0,np.minimum(r[i],r[j])-np.maximum(l[i],l[j]))*np.maximum(0,np.minimum(b[i],b[j])-np.maximum(t[i],t[j]))
        iou=inter/(area[i]+area[j]-inter)
        for k in np.where(iou>=.5)[0]:
            p,q=a.index[i[k]],a.index[j[k]]
            rows.append((p,q,d.annotation_id[p],d.annotation_id[q],iou[k],d.split[p]!=d.split[q],d.species[p]==d.species[q]))
    pairs=pd.DataFrame(rows,columns='p q id1 id2 iou crosses same_label'.split()).sort_values('iou',ascending=False)
    pairs.to_csv('reports/overlap.csv',index=False)
    dev=pairs[(d.split.to_numpy()[pairs.p]!='test')&(d.split.to_numpy()[pairs.q]!='test')]
    print(len(pairs),pairs.crosses.sum(),len(dev))
    if len(dev)>=8:
        cv2.imwrite('reports/overlap.png',np.vstack([np.hstack([x[p],x[q]]) for p,q in dev[['p','q']].values[:8]]))
if __name__=='__main__':
    screen()

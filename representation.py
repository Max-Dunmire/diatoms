"""P6-B descriptive PCA and grouped retrieval diagnostics on frozen CLS vectors."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from retrieval import read

def main(root):
    train,val,x,v=read(root)
    out=Path('reports/P4-01')/root.name
    x=x[:,0].astype(float)
    mean=x.mean(0)
    cov=np.cov(x,rowvar=False)
    variance,basis=np.linalg.eigh(cov)
    weight=variance/variance.sum()
    coords=(v[:,0]-mean)@basis[:,::-1][:,:2]
    np.savez_compressed(out/'pca.npz',mean=mean,basis=basis[:,::-1],variance=variance[::-1],
                        val_ids=val.annotation_id.to_numpy(),projection=coords)
    with np.load(out/'cls.npz') as f:
        assert np.array_equal(f['specimen'],val.annotation_id)
        ix=train.reset_index(drop=True).set_index('annotation_id')
        pred=ix.loc[f['references'][:,0]]
        assert not set(pred.parent)&set(val.parent)
        hit=(ix.species.loc[f['references'][:,:5].flatten()].to_numpy().reshape(len(val),5)==val.species.to_numpy()[:,None])
    m=dict(effective_rank=float(np.exp(-np.sum(weight*np.log(weight.clip(min=1e-16))))),
           variance_share=weight[-2:].sum(),species_hit1=hit[:,0].mean(),species_hit5=hit.any(1).mean(),
           genus_hit1=(pred.species.str.split().str[0].to_numpy()==val.species.str.split().str[0].to_numpy()).mean())
    (out/'pca.json').write_text(json.dumps(m,indent=2))
    print(m)
    fig,axes=plt.subplots(1,3,figsize=(15,6),layout='constrained',sharex=True,sharey=True)
    fig.suptitle(f"Grouped validation · training PCA of frozen CLS vectors · {m['variance_share']:.1%} variance in two axes")
    for ax,key,s in zip(axes,['Species','Genus','Parent source'],[val.species,val.species.str.split().str[0],val.parent]):
        ax.scatter(*coords.T,c='#C5CAD0',s=3,alpha=.35,rasterized=True)
        for k in s.value_counts().head(5).index:
            ax.scatter(*coords[s==k].T,s=3,alpha=.6,label=k,rasterized=True)
        ax.set(title=key+' · five largest groups',xlabel='PC 1')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.14),fontsize=7,markerscale=3,frameon=False)
    axes[0].set_ylabel('PC 2')
    fig.savefig(out/'pca.png',dpi=130)
if __name__=='__main__':
    main(Path(sys.argv[1]))

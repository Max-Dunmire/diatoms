"""Development-only calibration utilities. Unknown is the positive class."""
import numpy as np

def probability(x,temp):
    z=np.asarray(x,dtype=float)/temp
    z-=z.max(1,keepdims=True)
    return np.exp(z)/np.exp(z).sum(1,keepdims=True)

def temperature(x,y):
    # NLL convex in inverse temperature. Solve its derivative by bisection.
    x=np.asarray(x,dtype=float)
    a,b=.01,100.
    for _ in range(60):
        beta=(a+b)/2
        slope=((probability(x,1/beta)*x).sum(1)-x[np.arange(len(y)),y]).mean()
        if slope>0:
            b=beta
        else:
            a=beta
    return 1/beta

def calibration(x,y,temp,bins=15):
    p=probability(x,temp)
    q=p.max(1)
    correct=p.argmax(1)==y
    index=np.minimum((q*bins).astype(int),bins-1)
    n=np.bincount(index,minlength=bins)
    conf=np.bincount(index,weights=q,minlength=bins)/n.clip(min=1)
    acc=np.bincount(index,weights=correct,minlength=bins)/n.clip(min=1)
    z=np.asarray(x,dtype=float)/temp
    nll=np.mean(np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y])
    return dict(nll=float(nll),brier=float(np.mean((p*p).sum(1)-2*p[np.arange(len(y)),y]+1)),
                ece=float((n*np.abs(conf-acc)).sum()/len(y)),n=n.tolist(),
                confidence=conf.tolist(),accuracy=acc.tolist())

def anomaly(x,temp):
    p=probability(x,temp)
    return {'msp':1-p.max(1),'entropy':-(p*np.log(p.clip(min=1e-300))).sum(1),
            'energy':-temp*np.logaddexp.reduce(np.asarray(x,dtype=float)/temp,axis=1)}

def curves(known,unknown,correct):
    # Reject scores >= threshold. Process equal scores together.
    z=np.r_[known,unknown]
    if not len(known) or not len(unknown) or not np.isfinite(z).all():
        raise ValueError('Two nonempty finite score arrays required')
    ix=np.argsort(-z,kind='stable')
    pos=(ix>=len(known)).astype(int)
    last=np.r_[z[ix][1:]!=z[ix][:-1],True]
    def cum(v):
        return np.r_[0,np.cumsum(v)[last]]
    tp,fp=cum(pos),cum(1-pos)
    tpr=tp/len(unknown)
    fpr=fp/len(known)
    precision=np.where(tp+fp==0,1,tp/(tp+fp).clip(min=1))
    err=np.r_[~np.asarray(correct,dtype=bool),np.zeros(len(unknown),bool)][ix]
    remaining=len(known)-fp
    risk=(err.sum()-cum(err))/remaining.clip(min=1)
    risk[remaining==0]=np.nan
    return dict(threshold=np.r_[np.inf,z[ix][last]],tpr=tpr,fpr=fpr,precision=precision,
                coverage=1-fpr,risk=risk,unknown_accept=1-tpr,
                prevalence=len(unknown)/len(z),auroc=np.trapezoid(tpr,fpr),
                ap=np.dot(np.diff(tpr),precision[1:]))

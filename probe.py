"""P4-01 feature probes. Train small heads locally on cached embeddings."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
from retrieval import read
from metrics import metrics
from prepare import sha
import pandas as pd
import numpy as np

def make_head(head,n):
    if head=='linear':
        return nn.Linear(384,n)
    if head=='mlp':
        return nn.Sequential(nn.Linear(384,256),nn.GELU(),nn.Linear(256,n))
    raise ValueError(head)


def features(root,percent):
    train,val,x,v=read(root)
    if percent != 100:
        nested=pd.read_csv('manifests/parent-nested42.csv').set_index('annotation_id')
        assert nested.index.is_unique and set(train.annotation_id)==set(nested.index)
        rows=nested.loc[train.annotation_id]
        assert np.array_equal(rows.species,train.species)
        select=rows[str(percent)].to_numpy()==1
        train,x=train.iloc[select],x[select]
    return train,val,x,v


def train(root,rep,head,seed,through,percent=100):
    device = 'cpu'
    train,val,x,v=features(root,percent)
    j=['cls','mean','masked'].index(rep)
    meta=json.loads(Path('manifests/parent-train-v1.json').read_text())
    labels=pd.Index(meta['labels'])
    y=torch.tensor(labels.get_indexer(train.species),device=device)
    truth=labels.get_indexer(val.species)
    xt=torch.from_numpy(x[:,j]).to(device)
    xv=torch.from_numpy(v[:,j]).to(device)
    std,mu=torch.std_mean(xt,dim=0)
    xt=(xt-mu)/std.clamp_min(1e-6)
    xv=(xv-mu)/std.clamp_min(1e-6)
    assert len(torch.unique(y))==len(labels)
    cfg=dict(percent=percent,train_count=len(y),train_ids=hashlib.sha256(train.annotation_id.to_numpy().tobytes()).hexdigest(),cache=root.name,code=sha(Path(__file__)),seed=seed,head=head,rep=rep,
             device=device,parameters=sum(p.numel() for p in
             make_head(head,len(labels)).parameters()),batch=256,lr=.001,epochs=12,decay=.0001,torch=str(torch.__version__))
    folder=Path('runs')/f'P4-01-{rep}-{head}-s{seed}'
    if percent!=100:
        folder=folder.with_name(folder.name+f"-pct{percent}")
    folder.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    g=torch.Generator().manual_seed(seed)
    net=make_head(head,len(labels)).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['decay'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['epochs'])
    last=folder/'last.pt'
    history=[]
    best=None
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=True)
        assert ck['cfg']==cfg
        net.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['schedule'])
        g.set_state(ck['rng'])
        best,history=ck['best'],ck['history']
    for epoch in range(len(history)+1,min(through,cfg['epochs'])+1):
        if Path('overnight/STOP').exists():
            return
        net.train()
        import time
        start=time.monotonic()
        for ids in torch.randperm(len(y),generator=g).split(cfg['batch']):
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(net(xt[ids]),y[ids]).backward()
            opt.step()
        sched.step()
        with torch.no_grad():
            scores=net.eval()(xv).cpu()
        m=metrics(truth,scores.numpy(),meta['counts'])
        history.append(dict(epoch=epoch,steps=epoch*((len(y)+255)//256),
                            peak_bytes=0,seconds=time.monotonic()-start,macro_f1=m['macro_f1'],
                            top3=m['top3'],rare=m['rare']['recall']))
        if best is None or best['f1']<m['macro_f1']:
            best=dict(model={k:v.cpu().clone() for k,v in net.state_dict().items()},
                      epoch=epoch,f1=m['macro_f1'],scores=scores)
        tmp=folder/'state.part'
        torch.save(dict(cfg=cfg,model=net.state_dict(),optimizer=opt.state_dict(),
                        schedule=sched.state_dict(),rng=g.get_state(),history=history,
                        best=best,mean=mu,std=std),tmp)
        tmp.replace(last)
        print(history[-1],sha(last),flush=True)
    if best is not None:
        net.load_state_dict(best['model'])
        with torch.no_grad():
            torch.testing.assert_close(net.eval()(xv).cpu(),best['scores'])
        np.savez_compressed(folder/'validation.npz',logits=best['scores'].numpy(),truth=truth,
            specimen=val.annotation_id.to_numpy(),source=val.image_id.to_numpy())
        (folder/'metrics.json').write_text(json.dumps(dict(cfg=cfg,history=history,
            selected=best['epoch'],metrics=metrics(truth,best['scores'].numpy(),meta['counts'])),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('rep',choices=['cls','mean','masked'])
    p.add_argument('head',choices=['linear','mlp'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--through',type=int,default=1)
    p.add_argument('--percent',type=int,choices=[1,5,10,25,50,100],default=100)
    train(**vars(p.parse_args()))

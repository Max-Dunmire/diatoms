"""Run from project root. All optimization is restricted to Colab T4."""
import argparse
import fcntl
import json
import os
import platform
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from torch import nn

from metrics import metrics
from prepare import CACHE, TABLE, META, resize, sha

STOP = Path('overnight/STOP')
RECIPES = json.loads(Path('configs/recipes.json').read_text())


def save(path, value):
    tmp = path.with_suffix('.part')
    if path.suffix == '.pt':
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # In-memory indexing, no worker processes.
    return torch.Generator().manual_seed(seed)


def model_for(c, pretrained=False):
    weights = 'IMAGENET1K_V1' if pretrained and c['init']=='imagenet' else None
    net = torchvision.models.get_model(c['arch'], weights=weights,
                                       num_classes=1000 if weights else 101)
    if c['stem']=='gray':
        net.conv1 = nn.Conv2d(1,64,3,2,1,bias=False)
        net.maxpool = nn.Identity()
    if weights:
        net.fc = nn.Linear(net.fc.in_features,101)
    if c['freeze']:
        net.requires_grad_(False)
        net.fc.requires_grad_(True)
    return net


def transform(x, c, meta, augment=False):
    if augment and c['augment']=='quarter':
        k = torch.randint(4,(len(x),),device=x.device)
        x = torch.stack([x.rot90(i,(-2,-1)) for i in range(4)],1)[torch.arange(len(x),device=x.device),k]
    x = x.float()/255
    if c['norm']=='imagenet':
        mean = x.new_tensor([.485,.456,.406])[:,None,None]
        std = x.new_tensor([.229,.224,.225])[:,None,None]
        return (x-mean)/std
    return (x-meta['mean'])/meta['std']


def dataset(meta, split, device):
    df = pd.read_csv(TABLE,keep_default_na=False)
    df = df[df.split==split]
    pixels = np.load(CACHE,mmap_mode='r')
    x = torch.from_numpy(pixels[df.index.to_numpy()]).unsqueeze(1)
    if device=='cuda' and torch.cuda.mem_get_info()[0] > x.numel()+4*2**30:
        x = x.cuda()
    y = torch.tensor(pd.Index(meta['labels']).get_indexer(df.species),device=device)
    assert y.min() >= 0
    return x,y,df


@torch.no_grad()
def predict(net, x, c, meta, turn=0):
    net.eval()
    device = next(net.parameters()).device
    with torch.autocast('cuda',enabled=device.type=='cuda'):
        return torch.cat([net(transform(b.to(device).rot90(turn,(-2,-1)),c,meta)).float()
                          for b in x.split(c['batch'])])


def snapshot(net,opt,sched,scaler,gen):
    return dict(model=net.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                scaler=scaler.state_dict(),python=random.getstate(),numpy=np.random.get_state(),
                cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),sampler=gen.get_state())


def restore(state,net,opt,sched,scaler,gen):
    net.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    sched.load_state_dict(state['scheduler'])
    scaler.load_state_dict(state['scaler'])
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu'])
    torch.cuda.set_rng_state_all(state['cuda'])
    gen.set_state(state['sampler'])


@torch.no_grad()
def fixed_scores(net,x,c,meta):
    return net.eval()(transform(x.to(next(net.parameters()).device),c,meta)).cpu()


def load_best(folder,device):
    best = torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    net = model_for(best['config']).to(device)
    net.load_state_dict(best['model'])
    scores = fixed_scores(net,best["fixed"],best["config"],best["meta"])
    torch.testing.assert_close(scores.cpu(),best['scores'],rtol=.001,atol=.001)
    return net,best


def run(folder,c,meta,smoke,limit):
    import google.colab
    assert torch.cuda.get_device_name() in ('Tesla T4','NVIDIA T4')
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'validation.json').exists():
        raise SystemExit('Already evaluated')
    gen = seed_all(c['seed'])
    x,y,_ = dataset(meta,'train','cuda')
    vx,vy,_ = dataset(meta,'val','cuda')
    if smoke:
        # Sorted paths can be entirely one species. Use diverse examples.
        ids = torch.randperm(len(y),generator=gen)[:16]
        x,y = x[ids],y[ids]
    if smoke and (folder/"smoke.json").exists():
        raise SystemExit("Smoke already completed")
    last = folder/'last.pt'
    net = model_for(c,not last.exists()).cuda()
    opt = getattr(torch.optim,c['optimizer'])(filter(lambda p:p.requires_grad,net.parameters()),
                                            lr=c['lr'],weight_decay=c['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,c['epochs'])
    scaler = torch.amp.GradScaler('cuda')
    weights = torch.tensor(meta['counts'],device='cuda').float().rsqrt() if c['loss']=='sqrt' else None
    env = dict(python=platform.python_version(),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
               cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),torchvision=torchvision.__version__,
               numpy=np.__version__,pandas=pd.__version__,opencv=cv2.__version__,precision='AMP fp16',
               parameters=sum(p.numel() for p in net.parameters()),
               trainable=sum(p.numel() for p in net.parameters() if p.requires_grad))
    history = []
    best = -1
    if last.exists():
        state = torch.load(last,map_location='cpu',weights_only=False)
        assert state['config']==c and state['meta']==meta
        saved_best = torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
        if saved_best["epoch"] > state["epoch"]:
            raise RuntimeError("Interrupted checkpoint pair. Restore last verified export.")
        del saved_best
        restore(state,net,opt,sched,scaler,gen)
        history,best = state['history'],state['best']
        save(folder/"history.json",history)
        if limit and len(history)>=limit:
            return
        del state
    save(folder/'config.json',c)
    save(folder/'environment.json',env)
    for epoch in range(len(history)+1,c['epochs']+1):
        if STOP.exists():
            return
        net.train()
        if c['freeze']:
            net.eval()
            net.fc.train()
        start = time.monotonic()
        lr = opt.param_groups[0]['lr']
        losses,norms = [],[]
        for idx in torch.randperm(len(y),generator=gen).split(c['batch']):
            b = transform(x[idx].cuda(),c,meta,True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                loss = nn.functional.cross_entropy(net(b),y[idx],weight=weights)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norms.append(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in net.parameters()
                                                               if p.grad is not None])))
            scaler.step(opt)
            scaler.update()
            losses.append(loss.detach()*len(idx))
        sched.step()
        if smoke:
            with torch.no_grad():
                train_acc = (net(transform(x,c,meta)).argmax(1)==y).float().mean().item()
            if train_acc==1 and loss.item()<.05:
                save(folder/'smoke.json',dict(steps=epoch,accuracy=train_acc,loss=loss.item()))
                return
            continue
        scores = predict(net,vx,c,meta)
        m = metrics(vy.cpu().numpy(),scores.cpu().numpy(),meta['counts'])
        norms = torch.stack(norms)
        record = dict(epoch=epoch,lr=lr,train_loss=(sum(losses)/len(y)).item(),
                      val_loss=nn.functional.cross_entropy(scores,vy).item(),
                      grad_norm=norms[norms.isfinite()].mean().item(),
                      skipped=int((~norms.isfinite()).sum()),batches=len(losses),
                      f1=m['macro_f1'],top3=m['top3'],rare=m['rare']['recall'],
                      peak_bytes=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
        history.append(record)
        if record['f1']>best:
            best = record['f1']
            fixed = vx[:16].cpu()
            save(folder/'best.pt',dict(config=c,meta=meta,epoch=epoch,model=net.state_dict(),
                                       fixed=fixed,scores=fixed_scores(net,fixed,c,meta)))
        save(last,dict(**snapshot(net,opt,sched,scaler,gen),config=c,meta=meta,
                       epoch=epoch,history=history,best=best))
        save(folder/'history.json',history)
        print(record,flush=True)
        if limit and epoch >= limit:
            return
    if smoke:
        raise RuntimeError('Overfit check failed')


@torch.no_grad()
def evaluate(folder,split):
    net,best = load_best(folder,'cuda')
    c,meta = best['config'],best['meta']
    assert c['epochs']==len(json.loads((folder/'history.json').read_text()))
    assert sha(TABLE)==meta['manifest_sha'] and sha(CACHE)==meta['cache_sha']
    x,y,df = dataset(meta,split,'cuda')
    scores = predict(net,x,c,meta)
    m = metrics(y.cpu().numpy(),scores.cpu().numpy(),meta['counts'])
    m.update(epoch=best['epoch'],labels=meta['labels'])
    if split=='val':
        history = json.loads((folder/'history.json').read_text())
        assert abs(m['macro_f1']-max(r['f1'] for r in history)) < 1e-5
        if c['recipe'] in ('P2-00','P2-02'):
            m['turn_f1'] = [metrics(y.cpu().numpy(),predict(net,x,c,meta,k).cpu().numpy(),
                                    meta['counts'])['macro_f1'] for k in range(1,4)]
        b = x[:1].cuda()
        with torch.autocast('cuda'):
            for _ in range(20):
                net(transform(b,c,meta))
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(100):
                net(transform(b,c,meta))
                torch.cuda.synchronize()
            m['latency_ms'] = (time.perf_counter()-start)*10
        np.savez_compressed(folder/'validation.npz',logits=scores.cpu().numpy(),
                            truth=y.cpu().numpy(),source=df.image_id.to_numpy(),
                            specimen=df.annotation_id.to_numpy())
    save(folder/('validation.json' if split=='val' else 'test.json'),m)
    print(split,best['epoch'],m['macro_f1'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['smoke','train','validate','verify','infer','test'])
    parser.add_argument('--recipe',choices=RECIPES,default='P2-00')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument("--through",type=int,help="Stop after this absolute epoch for export")
    parser.add_argument('--image')
    parser.add_argument('--locked-finalist',action='store_true')
    args = parser.parse_args()
    smoke = args.action=='smoke'
    c = dict(RECIPES['P2-00'],**RECIPES[args.recipe])
    c.update(recipe=args.recipe,seed=args.seed,code={p:sha(Path(p)) for p in
             ('phase2.py','metrics.py','prepare.py')})
    folder = Path('runs')/f'{args.recipe}-d100v1-s{args.seed}'
    if STOP.exists():
        return
    Path('runs').mkdir(exist_ok=True)
    lock = open('runs/phase2.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.action in ('train','smoke'):
        meta = json.loads(META.read_text())
        assert sha(TABLE)==meta['manifest_sha'] and sha(CACHE)==meta['cache_sha']
        if smoke:
            folder = folder/'smoke'
            c.update(weight_decay=0,epochs=150,batch=16,augment='none',loss='ce')
        else:
            assert Path('runs/P2-00-d100v1-s42/smoke/smoke.json').exists()
        run(folder,c,meta,smoke,args.through)
    elif args.action=='verify':
        _,best = load_best(folder,'cuda' if torch.cuda.is_available() else 'cpu')
        assert best['config']==c
        print('Fixed batch reload passed',best['epoch'])
    elif args.action=='infer':
        net,best = load_best(folder,'cpu')
        x = torch.from_numpy(resize(cv2.imread(args.image,0)))[None,None]
        values,indices = predict(net,x,best['config'],best['meta']).softmax(1)[0].topk(5)
        print([(best['meta']['labels'][i],float(p)) for i,p in zip(indices,values)])
    elif args.action=='validate':
        evaluate(folder,'val')
    elif args.locked_finalist and not (folder/'test.json').exists():
        evaluate(folder,'test')
    else:
        parser.error('Require --locked-finalist and no previous test evaluation')


if __name__=='__main__':
    main()

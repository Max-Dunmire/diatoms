"""Stage 2 ResNet-18 pilot. Run from a separate 96 px workspace."""
import argparse
from pathlib import Path
import json
import os
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torchvision
from torchvision.models import resnet18
import phase2
from metrics import metrics
from prepare import sha

ROOT=Path('runs')
PIXELS=Path('unlabeled.npy')
EXPECTED='d4d56c7ac59c5567486eb05166b1c328b0c15d9caf7ce12f9e316f3dded5f964'
BASE=phase2.model_for
SCHEDULE=dict(epochs=12,batch=256,lr=.0001,weight_decay=.0001,temperature=.2,seed=42)
NORM=dict(norm='imagenet',augment='quarter')

def exported(folder):
    """Pause after each epoch until the workspace has verified this exact state."""
    if not os.environ.get('VERIFY_EXPORTS'):
        return
    inventory={p.name:sha(p) for p in folder.iterdir() if p.suffix in ('.pt','.json','.npz')}
    phase2.save(folder/'SHA256',inventory)
    ticket=sha(folder/'SHA256')
    ready=folder/'ready'
    ready.write_text(ticket)
    end=time.monotonic()+300
    while not (folder/'ack').exists() or (folder/'ack').read_text().strip()!=ticket:
        if phase2.STOP.exists() or time.monotonic()>end:
            raise SystemExit(2)
        time.sleep(.25)
    ready.unlink()


def view(x):
    # Keep the complete outline, including both tips of long specimens.
    z=phase2.transform(x,NORM,None,True)
    mu=z.mean((-1,-2),keepdim=True)
    factor=torch.empty(len(x),1,1,1,device=x.device).uniform_(.9,1.1)
    return mu+(z-mu)*factor+torch.randn_like(z[:,:1])*.02


def pretrain(path):
    assert path in ('D','F') and sha(PIXELS)==EXPECTED
    cfg=dict(SCHEDULE,path=path,pixels=EXPECTED,runner=sha(Path(__file__)),
             trainer=sha(Path('phase2.py')),torch=str(torch.__version__),
             torchvision=str(torchvision.__version__),gpu=torch.cuda.get_device_name())
    dst=ROOT/f'SSL-{path}'
    dst.mkdir(parents=True,exist_ok=True)
    last=dst/'last.pt'
    gen=phase2.seed_all(cfg['seed'])
    x=torch.from_numpy(np.load(PIXELS)).unsqueeze(1).cuda()
    assert x.shape==(41352,1,96,96) and x.dtype==torch.uint8
    encoder=resnet18(weights='IMAGENET1K_V1' if path=='D' and not last.exists() else None)
    encoder.fc=nn.Identity()
    net=nn.Sequential(encoder,nn.Linear(512,512,bias=False),nn.BatchNorm1d(512),
                      nn.ReLU(),nn.Linear(512,128)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['epochs'])
    scaler=torch.amp.GradScaler('cuda')
    history=[]
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False)
        assert cfg==ck['config']
        phase2.restore(ck,net,opt,sched,scaler,gen)
        history=ck['history']
        del ck
    phase2.save(dst/'config.json',cfg)
    for epoch in range(len(history)+1,cfg['epochs']+1):
        if phase2.STOP.exists():raise SystemExit(2)
        start=time.monotonic()
        losses=[]
        skipped=0
        for ids in torch.randperm(len(x),generator=gen).split(cfg['batch']):
            b=x[ids]
            with torch.autocast('cuda'):
                z=net(torch.cat((view(b),view(b))))
            z=F.normalize(z.float(),dim=1)
            logits=z@z.T/cfg['temperature']
            logits.fill_diagonal_(-torch.inf)
            positive=(torch.arange(len(z),device=z.device)+len(b))%len(z)
            loss=F.cross_entropy(logits,positive)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scale=scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped+=int(scaler.get_scale()<scale)
            losses.append(loss.detach()*len(b))
        sched.step()
        row=dict(epoch=epoch,loss=float(sum(losses)/len(x)),skipped=skipped,steps=len(losses),
                 seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated())
        assert np.isfinite(row['loss']) and skipped<len(losses)
        history.append(row)
        if epoch in (6,12):
            phase2.save(dst/f'encoder-{epoch}.pt',dict(model=encoder.state_dict(),epoch=epoch,config=cfg))
        phase2.save(last,dict(**phase2.snapshot(net,opt,sched,scaler,gen),config=cfg,history=history))
        phase2.save(dst/'history.json',history)
        print(path,row,flush=True)
        exported(dst)


def build(c,pretrained=False):
    # Generate identical task heads within B/D and A/F, then change only encoder tensors.
    model=BASE(c,pretrained)
    if pretrained and c['stage']:
        file=ROOT/f"SSL-{c['path']}"/f"encoder-{c['stage']}.pt"
        assert sha(file)==c['encoder_sha']
        ck=torch.load(file,map_location='cpu',weights_only=True)
        assert ck['epoch']==c['stage'] and ck['config']['path']==c['path']
        info=model.load_state_dict(ck['model'],strict=False)
        assert info.missing_keys==['fc.weight','fc.bias'] and not info.unexpected_keys
    return model


def probe(cfg,meta):
    folder=ROOT/f"probe-{cfg['path']}-{cfg['stage']}"
    folder.mkdir(parents=True,exist_ok=True)
    gen=phase2.seed_all(42)
    net=build(cfg,True)
    net.fc=nn.Identity()
    net.cuda().eval()
    def features(split):
        pixels,y,df=phase2.dataset(meta,split,'cuda')
        with torch.no_grad():
            f=torch.cat([net(phase2.transform(x.cuda(),cfg,meta)) for x in pixels.split(256)])
        return f,y,df
    x,y,t=features('train')
    v,w,d=features('val')
    assert (len(x),len(v))==(4137,10755)
    sv=torch.linalg.svdvals(x-x.mean(0))
    eig=sv.square()/sv.square().sum()
    rank=torch.exp(-torch.special.xlogy(eig,eig).sum())
    sims=F.normalize(v)@F.normalize(x).T
    idx=sims.argmax(1)
    diag=dict(effective_rank=rank.item(),feature_std=x.std(0).mean().item(),
              nn_accuracy=(y[idx]==w).float().mean().item(),cosine=sims.max(1).values.mean().item())
    phase2.seed_all(42)
    head=nn.Linear(512,101).cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.0001)
    std,mean=torch.std_mean(x,dim=0)
    x,v=[(z-mean)/std.clamp_min(1e-6) for z in (x,v)]
    for epoch in range(30):
        if phase2.STOP.exists():raise SystemExit(2)
        for ids in torch.randperm(len(x),generator=gen).split(256):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(head(x[ids]),y[ids]).backward()
            opt.step()
    with torch.no_grad():scores=head(v).cpu().numpy()
    m=metrics(w.cpu().numpy(),scores,meta['full_counts'])
    phase2.save(folder/'probe.pt',dict(head=head.state_dict(),mean=mean,std=std,config=cfg))
    np.savez_compressed(folder/'probe.npz',logits=scores,truth=w.cpu().numpy(),specimen=d.annotation_id.to_numpy(),
                        source=d.image_id.to_numpy(),neighbor=t.annotation_id.to_numpy()[idx.cpu().numpy()])
    phase2.save(folder/'probe.json',dict(**diag,macro_f1=m['macro_f1'],top3=m['top3']))
    print(folder,diag,m['macro_f1'],flush=True)
    exported(folder)


def run(action,path,stage):
    assert torch.cuda.device_count()==1 and (os.environ.get('RUNPOD_POD_ID') or
            (os.environ.get('COLAB_RELEASE_TAG') and 'T4' in torch.cuda.get_device_name()))
    if phase2.STOP.exists():raise SystemExit(2)
    if action=='pretrain':
        return pretrain(path)
    if path in ('A','B'):stage=0
    assert not (path=='B' and action=='tune'), 'Reuse P6A-06-10'
    phase2.TABLE=Path('downstream.csv.gz')
    phase2.META=Path('downstream.json')
    phase2.CACHE=Path('downstream.npy')
    meta=json.loads(phase2.META.read_text())
    assert meta['unlabeled_sha']==EXPECTED and meta['percent']=='10'
    assert sha(phase2.TABLE)==meta['manifest_sha'] and sha(phase2.CACHE)==meta['cache_sha']
    cfg=phase2.RECIPES['P2-00'] | phase2.RECIPES['P2-06']
    cfg.update(init='imagenet' if path in ('B','D') else 'scratch',path=path,stage=stage,
               seed=42,recipe=f'T-{path}-{stage}',runner=sha(Path(__file__)),
               trainer=sha(Path('phase2.py')),metadata=sha(phase2.META),
               encoder_sha=sha(ROOT/f'SSL-{path}'/f'encoder-{stage}.pt') if stage else None)
    if action=='probe':
        assert not (ROOT/f'probe-{path}-{stage}'/'probe.json').exists()
        return probe(cfg,meta)
    phase2.model_for=build
    phase2.export_epoch=exported
    phase2.metrics=lambda y,z,_:metrics(y,z,meta['full_counts'])
    folder=ROOT/(cfg['recipe']+'-d100v1-s42')
    if not (folder/'validation.json').exists():
        phase2.run(folder,cfg,meta,False,None)
        if phase2.STOP.exists():raise SystemExit(2)
        phase2.evaluate(folder,'val')
        exported(folder)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('pretrain','probe','tune'))
    parser.add_argument('path',choices=list('ABDF'))
    parser.add_argument('--stage',type=int,choices=[6,12],default=12)
    args=parser.parse_args()
    run(args.action,args.path,args.stage)

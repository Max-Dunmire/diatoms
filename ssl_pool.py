"""Continuation on the pooled plankton then train-only diatoms. No task labels."""
from pathlib import Path
import copy,json,math,sys,time,os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from plankton_trial import backbone,encoder,RUNS
from plankton_views import view
import phase2 as p
from prepare import sha

DIM={'dino':384,'res':512,'conv':768}
BATCH=256
SIZE=112
BLOCK=200


class Projection(nn.Module):
    def __init__(self,width,outputs):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(width,512),nn.GELU(),nn.Linear(512,128))
        self.centroids=nn.Linear(128,outputs,bias=False)
    def forward(self,x):
        return self.centroids(F.normalize(self.project(x).float(),dim=-1))


class Learner(nn.Module):
    def __init__(self,key,init):
        super().__init__()
        self.body=encoder(backbone(key,init),key)
        if key=='dino':
            self.cls=Projection(384,1024)
            self.patch=Projection(384,256)
        else:
            self.cls=nn.Sequential(nn.Linear(DIM[key],512,bias=False),nn.BatchNorm1d(512),
                                   nn.ReLU(),nn.Linear(512,128))


def simclr(model,images):
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=images.is_cuda):
        features=model.body(images)
        z=model.cls(features)
    z=F.normalize(z.float(),dim=1)
    similarity=z@z.T/.2
    similarity.fill_diagonal_(-torch.inf)
    positive=(torch.arange(len(z),device=z.device)+len(z)//2)%len(z)
    loss=F.cross_entropy(similarity,positive)
    return loss,torch.stack((loss.detach(),z.detach().std(0).mean(),(similarity.detach().argmax(1)==positive).float().mean()))


def distill(student,teacher,images,centers):
    # Same-view patch targets align spatially. The global targets use the other view.
    patches=(images.shape[-1]//14)**2
    chosen=torch.rand(len(images),patches,device=images.device).argsort(dim=1)[:,:patches//4]
    mask=torch.zeros(len(images),patches,device=images.device,dtype=torch.bool).scatter_(1,chosen,True)
    rows=torch.arange(len(images),device=images.device)[:,None]
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=images.is_cuda):
        with torch.no_grad():
            t=teacher.body(pixel_values=images).last_hidden_state
            tc=teacher.cls(t[:,0]).float()
            tp=teacher.patch(t[rows,chosen+1]).float()
        s=student.body(pixel_values=images,bool_masked_pos=mask).last_hidden_state
        sc=student.cls(s[:,0]).float()
        sp=student.patch(s[rows,chosen+1]).float()
    with torch.no_grad():
        cprob=F.softmax((tc-centers[0])/.07,dim=-1)
        pprob=F.softmax((tp-centers[1])/.07,dim=-1)
        centers[0].lerp_(tc.mean(0),.1)
        centers[1].lerp_(tp.mean((0,1)),.1)
    target=cprob.roll(len(images)//2,0)
    global_loss=-(target*F.log_softmax(sc/.1,-1)).sum(-1).mean()
    patch_loss=-(pprob*F.log_softmax(sp/.1,-1)).sum(-1).mean()
    # Encourage spread without treating the other view of the same crop as a negative.
    z=F.normalize(s[:,0].float(),dim=-1).reshape(2,len(images)//2,-1)
    with torch.no_grad():
        cos=z@z.transpose(1,2)
        cos.diagonal(dim1=1,dim2=2).fill_(-torch.inf)
        nearest=cos.argmax(2)
    other=z[torch.arange(2,device=z.device)[:,None],nearest]
    spread=-torch.log((other-z).norm(dim=-1).clamp_min(1e-6)).mean()
    loss=global_loss+patch_loss+.05*spread
    return loss,torch.stack((global_loss.detach(),patch_loss.detach(),z.detach().std(1).mean()))


def main(key,local):
    assert key in DIM and torch.cuda.device_count()==1 and os.environ.get('RUNPOD_POD_ID')
    assert not local or key=='res'
    folder=RUNS/('W-'+key+('-localssl' if local else '-ssl'))
    folder.mkdir(exist_ok=True,parents=True)
    last=folder/'last.pt'
    gen=p.seed_all(42)
    records={n:json.loads(Path(f'data/{n}-audit.json').read_text()) for n in ('whoi','life')}
    external=sum(r['kept'] for r in records.values())
    # Raw pixel cache contains train/val. Advanced-index training rows on CPU before GPU transfer.
    rows=np.load('data/ssl-rows.npy')
    assert len(rows)==len(np.unique(rows))==41352
    diatoms=torch.from_numpy(np.load('data/crops-96.npy',mmap_mode='r')[rows]).unsqueeze(1).cuda()
    if not local:
        mixed=torch.empty(external,1,96,96,dtype=torch.uint8,device='cuda')
        offset=0
        for n,r in records.items():
            fn=Path(f'data/{n}.u8')
            assert sha(fn)==r['sha256']
            a=np.memmap(fn,mode='c',dtype=np.uint8).reshape(-1,1,96,96)
            assert len(a)==r['kept']
            mixed[offset:offset+len(a)].copy_(torch.from_numpy(a))
            offset+=len(a)
            del a
    first=math.ceil(external/BATCH)
    total=first+4*math.ceil(len(rows)/BATCH)
    cfg=dict(key=key,method='DINO + masked patches' if key=='dino' else 'SimCLR',seed=42,
             first=first,steps=total,batch=BATCH,side=SIZE,local=local,draws=external+4*len(rows),
             sources=records if not local else {},lr=dict(res=.0001,conv=.00005,dino=.00001)[key],
             rows=sha(Path('data/ssl-rows.npy')),diatom_cache=sha(Path('data/crops-96.npy')),
             code={n:sha(Path(n)) for n in ('ssl_pool.py','plankton_trial.py','plankton_views.py','baseline_trial.py','phase2.py')},
             gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),precision='autocast bfloat16')
    p.save(folder/'config.json',cfg)
    student=Learner(key,not last.exists()).cuda().train()
    teacher=copy.deepcopy(student).eval().requires_grad_(False) if key=='dino' else None
    centers=[torch.zeros(k,device='cuda') for k in (1024,256)] if teacher else []
    head=[v for k,v in student.named_parameters() if not k.startswith('body.')]
    opt=torch.optim.AdamW([dict(params=student.body.parameters(),lr=cfg['lr']),dict(params=head,lr=.0005)],weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:min((i+1)/100,1)*(.1+.9*.5*(1+math.cos(math.pi*i/total))))
    scaler=torch.amp.GradScaler('cuda',enabled=False)
    records_log=[]
    start_step=0
    if last.exists():
        ck=torch.load(last,map_location='cpu',weights_only=False)
        assert cfg==ck['config']
        p.restore(ck,student,opt,schedule,scaler,gen)
        if teacher:
            teacher.load_state_dict(ck['teacher'])
            centers=[t.cuda() for t in ck['centers']]
        records_log=ck['history']
        start_step=records_log[-1]['step']
        del ck
    # Rebuild deterministic sample schedules for a matched number and size of optimizer steps.
    order=torch.Generator().manual_seed(172)
    if local:
        ids=torch.cat([torch.randperm(len(rows),generator=order) for _ in range(math.ceil(external/len(rows)))])[:external]
    else:ids=torch.randperm(external,generator=order)
    chunks=list(ids.split(BATCH))
    tailgen=torch.Generator().manual_seed(173)
    for _ in range(4):chunks.extend(torch.randperm(len(rows),generator=tailgen).split(BATCH))
    assert len(chunks)==total and min(map(len,chunks))>=2
    stats=[]
    tic=time.monotonic()
    for i in range(start_step,total):
        if p.STOP.exists():raise SystemExit(2)
        src=diatoms if local or i>=first else mixed
        x=src[chunks[i].cuda()]
        images=torch.cat([view(x,SIZE),view(x,SIZE)])
        opt.zero_grad(set_to_none=True)
        loss,diag=distill(student,teacher,images,centers) if teacher else simclr(student,images)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(student.parameters(),3.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if teacher:
            with torch.no_grad():
                torch._foreach_lerp_(list(teacher.parameters()),list(student.parameters()),.002*(1+math.cos(math.pi*i/total)))
        stats.append(torch.cat([torch.stack([loss.detach(),norm]),diag]))
        step=i+1
        if step in (first,total) or step%BLOCK==0 or step==10:
            values=torch.stack(stats).mean(0).tolist()
            rec=dict(step=step,steps=len(stats),source='diatom' if local or step>first else 'plankton',
                     seconds=time.monotonic()-tic,loss=values[0],norm=values[1],diagnostic=values[2:],
                     peak_bytes=torch.cuda.max_memory_allocated())
            assert np.isfinite(values).all()
            records_log.append(rec)
            print(key,rec,flush=True)
            if (step==first and not local) or step==total:
                label='local' if local else ('both' if step==total else 'external')
                p.save(folder/(label+'.pt'),dict(key=key,stage=label,step=step,config=cfg,
                   model=(teacher if teacher else student).body.state_dict()))
            if step!=10:
                p.save(last,dict(**p.snapshot(student,opt,schedule,scaler,gen),teacher=teacher.state_dict() if teacher else None,
                                 centers=centers,config=cfg,history=records_log))
            p.save(folder/'history.json',records_log)
            tic=time.monotonic()
            stats=[]

if __name__=='__main__':main(sys.argv[1],sys.argv[2]=='local')

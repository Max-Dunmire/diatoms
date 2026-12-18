# Run on a fresh Colab T4 with %run phase1.py

import requests,zipfile,shutil,os
from pathlib import Path
root=Path('/content/diatoms_phase1')
root.mkdir(exist_ok=True)
os.chdir(root)
url='https://www.kaggle.com/api/v1/datasets/download/michaelkloster/ude-diatoms-in-the-wild-2024'
with requests.get(url,stream=True,timeout=120) as response:
    response.raise_for_status()
    with open('ude.zip','wb') as f:
        shutil.copyfileobj(response.raw,f,2**20)
z=zipfile.ZipFile('ude.zip')
from collections import Counter
print(os.path.getsize('ude.zip'),len(z.filelist),Counter(p.split('/')[0] for p in z.namelist()).most_common(8),z.namelist()[:3])

import pandas as pd, numpy as np, cv2, torch, hashlib
p100=[p for p in z.namelist() if 'Subset_n100/' in p]
paths=sorted(p for p in p100 if p.endswith('.png'))
df=pd.DataFrame([p.split('/')[-3:] for p in paths],columns=['split','species','file'])
counts=pd.crosstab(df.species,df.split)[['train','val','test']]
counts['total']=counts.sum(axis=1)
assert counts.shape==(101,4) and len(paths)==67594 and counts.min().min()>0
counts.to_csv('counts.csv')
print(counts.sum(),counts.total.describe(),counts.nlargest(3,'total'),df.file.duplicated().sum())
print(z.read(next(p for p in p100 if p.endswith('_train.csv')))[:380])

pixels=np.empty((len(paths),96,96),np.uint8)
hashes=[]
for i,p in enumerate(paths):
    im=cv2.imdecode(np.frombuffer(z.read(p),np.uint8),0)
    h,w=im.shape
    hashes.append((h,w,hashlib.sha256(im.tobytes()).hexdigest()))
    scale=96/max(h,w)
    H,W=max(1,round(h*scale)),max(1,round(w*scale))
    y,x=(96-H)//2,(96-W)//2
    pixels[i].fill(round(im.mean()))
    pixels[i,y:y+H,x:x+W]=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
print('Repeated pixel arrays',len(paths)-len(set(hashes)))
data={}
for split in ['train','val','test']:
    idx=df.index[df.split==split]
    data[split]=(torch.from_numpy(pixels[idx]).unsqueeze(1).cuda(),
                 torch.tensor(counts.index.get_indexer(df.species[idx]),device='cuda'))
mean,std=torch.std_mean(data['train'][0].float()/255)[::-1]
print(mean.item(),std.item())

sources={}
for split in data:
    meta=pd.read_csv(z.open(next(p for p in p100 if p.endswith('_'+split+'.csv'))))
    sources[split]=set(meta.image_id)
    print(split,len(meta),len(sources[split]),'shared with train',len(sources['train']&sources[split]))
    assert set(meta.cutout_filename)==set(df.loc[df.split==split,'file'])

import torch, torchvision, time, json, copy
from torch import nn
from sklearn.metrics import f1_score
device='cuda'
def build(name):
    if name=='MLP':
        return nn.Sequential(nn.Flatten(),nn.Linear(96**2,512),nn.ReLU(),nn.Dropout(.3),
                             nn.Linear(512,256),nn.ReLU(),nn.Linear(256,101))
    if name=='CNN':
        layers=[]
        cin=1
        for cout in [32,64,128,256]:
            layers.extend([nn.Conv2d(cin,cout,3,padding=1,bias=False),
                           nn.BatchNorm2d(cout),nn.ReLU(),nn.MaxPool2d(2)])
            cin=cout
        return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(256,101))
    assert name=='ResNet18'
    model=torchvision.models.resnet18(weights=None,num_classes=101)
    model.conv1=nn.Conv2d(1,64,3,stride=2,padding=1,bias=False)
    model.maxpool=nn.Identity()
    return model

@torch.no_grad()
def evaluate(model,split):
    model.eval()
    X,Y=data[split]
    with torch.autocast('cuda'):
        scores=torch.cat([model((x.float()/255-mean)/std) for x in X.split(256)])
    top=scores.topk(3).indices
    return dict(acc=(top[:,0]==Y).float().mean().item(),
                top3=(top==Y[:,None]).any(1).float().mean().item(),
                f1=float(f1_score(Y.cpu(),top[:,0].cpu(),average='macro')))

def train(name,epochs=12):
    torch.manual_seed(42)
    model=build(name).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    scaler=torch.amp.GradScaler('cuda')
    X,Y=data['train']
    best=-1
    history=[]
    start=time.time()
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(Y),device='cuda').split(256):
            x=(X[idx].float()/255-mean)/std
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                loss=nn.functional.cross_entropy(model(x),Y[idx])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        schedule.step()
        metrics=evaluate(model,'val')
        history.append(metrics)
        if metrics['f1']>best:
            best=metrics['f1']
            selected=epoch+1
            state=copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    torch.save(dict(weights=state,classes=counts.index.tolist(),mean=mean.item(),
                    std=std.item(),epoch=selected),name+'.pt')
    result=dict(epoch=selected,seconds=round(time.time()-start,2),
                validation=history,test=evaluate(model,'test'))
    Path(name+'.json').write_text(json.dumps(result,indent=2))
    print(name,selected,result['seconds'],result['test'])
    return result

for name in ['MLP','CNN','ResNet18']:
    train(name)

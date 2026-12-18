"""P4-01 frozen DINOv2. Extract only grouped train and validation, from native crops."""
import hashlib
import json
import zipfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from prepare import TABLE, ARCHIVE, DIGEST, sha

REV='ed25f3a31f01632728cabb09d1542f84ab7b0056'
MODEL='facebook/dinov2-small'
GROUPS=Path('manifests/parent-train-v1.csv.gz')

def fit(im):
    h,w=im.shape
    a,b=[max(1,round(224*n/max(h,w))) for n in (h,w)]
    y,x=(224-a)//2,(224-b)//2
    p=np.full((224,224),round(im.mean()),dtype='uint8')
    p[y:y+a,x:x+b]=cv2.resize(im,(b,a),interpolation=cv2.INTER_AREA)
    mask=np.zeros_like(p)
    mask[y:y+a,x:x+b]=1
    # Include every patch intersecting the specimen crop, even for thin valves.
    return p,mask.reshape(16,14,16,14).any((1,3)).flatten()

def encoder(device):
    from transformers import AutoModel
    net=AutoModel.from_pretrained(MODEL,revision=REV,use_safetensors=True).eval().to(device)
    assert net.config.patch_size==14 and net.config.hidden_size==384
    return net.requires_grad_(False)

@torch.inference_mode()
def encode(net,ims):
    p,mask=map(np.stack,zip(*(fit(im) for im in ims)))
    device=next(net.parameters()).device
    x=torch.as_tensor(p,device=device)[:,None].float()/255
    x=(x-x.new_tensor([.485,.456,.406])[:,None,None])/x.new_tensor([.229,.224,.225])[:,None,None]
    out=net(pixel_values=x).last_hidden_state.float()
    patch=out[:,1:]
    m=torch.as_tensor(mask,device=device)[:,:,None]
    reps=torch.stack([out[:,0],patch.mean(1),(patch*m).sum(1)/m.sum(1)],1)
    assert reps.shape==(len(ims),3,384) and torch.isfinite(reps).all()
    return reps.cpu().numpy()

def source():
    d=pd.read_csv(TABLE)
    g=pd.read_csv(GROUPS)
    assert d.annotation_id.equals(g.annotation_id)
    return d.assign(grouped=g.split,parent=g.parent)

def extract():
    import transformers
    assert sha(ARCHIVE)==DIGEST.read_text().strip()
    d=source()
    meta=dict(model=MODEL,revision=REV,groups=sha(GROUPS),data=sha(TABLE),
              device='cuda' if torch.cuda.is_available() else 'cpu',code=sha(Path(__file__)),opencv=cv2.__version__,torch=str(torch.__version__),
              transformers=transformers.__version__,features=['cls','mean','masked'])
    key=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    root=Path('data/features')/key
    root.mkdir(parents=True,exist_ok=True)
    (root/'meta.json').write_text(json.dumps(meta,indent=2))
    net=encoder('cuda' if torch.cuda.is_available() else 'cpu')
    with zipfile.ZipFile(ARCHIVE) as z:
        for split in ['train','val']:
            a=d[d.grouped==split]
            for start in range(0,len(a),512):
                if Path('overnight/STOP').exists():
                    return
                b=a.iloc[start:start+512]
                dest=root/f'{split}-{start}.npz'
                if dest.exists():
                    with np.load(dest) as f:
                        assert np.array_equal(f['ids'],b.annotation_id) and f['key']==key
                        assert np.isfinite(f['features']).all()
                    continue
                def read(path):
                    return cv2.imdecode(np.frombuffer(z.read(path),np.uint8),0)
                features=np.concatenate([encode(net,[read(p) for p in b.path.iloc[i:i+32]])
                                         for i in range(0,len(b),32)])
                tmp=dest.with_suffix('.tmp.npz')
                np.savez(tmp,ids=b.annotation_id.to_numpy(),features=features,split=split,key=key)
                tmp.replace(dest)
                print(dest,sha(dest),flush=True)

if __name__=='__main__':
    extract()

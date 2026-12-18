"""Exploratory grouped validation attribution for a torchvision image classifier."""
from pathlib import Path
import json
import zipfile
import cv2
import numpy as np
import pandas as pd
import torch
from deployment_model import cpu_load
from phase2 import transform, predict
from frozen import encoder, source
from prepare import CACHE, ARCHIVE


def occlude(x):
    out=np.repeat(x[None],36,axis=0)
    for k,im in enumerate(out):
        i,j=divmod(k,6)
        im[i*16:i*16+16,j*16:j*16+16]=round(x.mean())
    return torch.from_numpy(out)[:,None]


def maps(net,best,x,target):
    c,m=best['config'],best['meta']
    activation=[]
    if c['arch']=='convnext_tiny': layer=net.features[7]
    elif c['arch']=='resnet50': layer=net.layer4
    else: raise ValueError('Unsupported attribution architecture: '+c['arch'])
    hook=layer.register_forward_hook(lambda mod,args,out:activation.append(out))
    try:
        scores=net(transform(torch.from_numpy(x.copy())[None,None],c,m))
    finally:
        hook.remove()
    assert scores.argmax(1).item()==target
    f=activation[0]
    gradient,=torch.autograd.grad(scores[0,target],f)
    cam=(gradient.mean((2,3),keepdim=True)*f.detach()).sum(1).relu()[0]
    drop=scores.detach()[0,target]-predict(net,occlude(x),c,m)[:,target]
    return f.detach()[0].abs().mean(0).numpy(),cam.numpy(),drop.reshape(6,6).numpy()


@torch.inference_mode()
def attention(net,im):
    from frozen import fit
    x=torch.from_numpy(fit(im)[0])[None,None].float()/255
    x=(x-x.new_tensor([.485,.456,.406])[:,None,None])/x.new_tensor([.229,.224,.225])[:,None,None]
    w=net(pixel_values=x,output_attentions=True).attentions[-1]
    return w[0,:,0,1:].mean(0).reshape(16,16).numpy()


def tile(a):
    p=cv2.normalize(a,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(cv2.resize(p,(144,144),interpolation=cv2.INTER_NEAREST),cv2.COLORMAP_INFERNO)


def run(name):
    folder=Path('reports')/name
    gallery=pd.read_csv(folder/'gallery.csv')
    run_path=Path('data/runpod-p306/runs')/name
    net,best=cpu_load(run_path)
    net.eval()
    din=encoder('cpu')
    din.set_attn_implementation('eager')
    d=source().query("grouped=='val'")
    pixels=np.load(CACHE,mmap_mode='r')
    panels,results,raw=[],[],[]
    with zipfile.ZipFile(ARCHIVE) as z:
        for r in gallery.itertuples():
            if Path('overnight/STOP').exists():return
            i,=d.index[d.annotation_id==r.query]
            x=pixels[i]
            im=cv2.imdecode(np.frombuffer(z.read(d.path[i]),np.uint8),0)
            target=best['meta']['labels'].index(r.predicted)
            f,cam,drop=maps(net,best,x,target)
            att=attention(din,im)
            cam6=cv2.resize(cam,(6,6),interpolation=cv2.INTER_LINEAR)
            att6=cv2.resize(att,(6,6),interpolation=cv2.INTER_AREA)
            def effect(m):return drop.flatten()[np.argsort(m,axis=None)[-6:]].mean()
            results.append([r.query,r.truth,r.predicted,r.count,effect(cam6),effect(att6),drop.mean(),drop.max(),(drop>0).mean()])
            raw.append((f,cam,att,drop))
            gray=cv2.cvtColor(cv2.resize(x,(144,144)),cv2.COLOR_GRAY2BGR)
            panels.append(np.hstack([gray,tile(f),tile(cam),tile(att),tile(drop)]))
    assert cv2.imwrite(str(folder/'attribution.png'),np.vstack(panels))
    np.savez_compressed(folder/'attribution.npz',feature=np.stack([r[0] for r in raw]),
        cam=np.stack([r[1] for r in raw]),attention=np.stack([r[2] for r in raw]),
        drop=np.stack([r[3] for r in raw]))
    cols=['query','truth','predicted','pair_count','cam6_logit_drop','attention6_logit_drop','all_tiles_mean_drop','max_tile_drop','fraction_tiles_positive']
    out=pd.DataFrame(results,columns=cols)
    out.to_csv(folder/'attribution.csv',index=False)
    (folder/'attribution.json').write_text(json.dumps(dict(model=name,branch='ConvNeXt-Tiny only; not the fused preview',queries=len(out),
        caveat='Validation-selected errors. Grad-CAM, DINO attention, and occlusion are exploratory and are not evidence of causal feature reliance.'),indent=2))
    print(out.to_string(index=False))
    print('means',out.iloc[:,4:].mean().to_dict())


if __name__=='__main__':
    import sys
    run(sys.argv[1])

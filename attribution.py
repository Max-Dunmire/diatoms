"""Matched gallery diagnostics on grouped validation, without fitting or relabeling."""
from pathlib import Path
import zipfile
import cv2
import numpy as np
import pandas as pd
import torch
from phase2 import transform, predict, load_best
from frozen import fit, encoder, source, ARCHIVE
from prepare import CACHE


def occlude(x):
    assert x.shape==(96,96)
    out = np.repeat(x[None],36,axis=0)
    for k,im in enumerate(out):
        i,j = divmod(k,6)
        im[i*16:i*16+16,j*16:j*16+16] = round(x.mean())
    return torch.from_numpy(out)[:,None]


def maps(net,best,x,target):
    c,m = best['config'],best['meta']
    activation = []
    hook = net.layer4.register_forward_hook(lambda mod,args,out: activation.append(out))
    try:
        scores = net(transform(torch.from_numpy(x.copy())[None,None],c,m))
    finally:
        hook.remove()
    assert scores.argmax(1).item()==target
    f = activation[0]
    gradient, = torch.autograd.grad(scores[0,target],f)
    cam = (gradient.mean((2,3),keepdim=True)*f.detach()).sum(1).relu()[0]
    drop = scores.detach()[0,target]-predict(net,occlude(x),c,m)[:,target]
    return f.detach()[0].abs().mean(0).numpy(),cam.numpy(),drop.reshape(6,6).numpy()


@torch.inference_mode()
def attention(net,im):
    x = torch.from_numpy(fit(im)[0])[None,None].float()/255
    x = (x-x.new_tensor([.485,.456,.406])[:,None,None])/x.new_tensor([.229,.224,.225])[:,None,None]
    w = net(pixel_values=x,output_attentions=True).attentions[-1]
    return w[0,:,0,1:].mean(0).reshape(16,16).numpy()


def tile(a):
    p = cv2.normalize(a,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(cv2.resize(p,(144,144),interpolation=cv2.INTER_NEAREST),cv2.COLORMAP_INFERNO)


def run(name):
    folder = Path('reports')/name
    gallery = pd.read_csv(folder/'gallery.csv')
    net,best = load_best(Path('runs')/name,'cpu')
    net.eval()
    din = encoder('cpu')
    din.set_attn_implementation('eager')
    d = source().query("grouped=='val'")
    pixels = np.load(CACHE,mmap_mode='r')
    panels,results,raw = [],[],[]
    with zipfile.ZipFile(ARCHIVE) as z:
        for r in gallery.itertuples():
            if Path('overnight/STOP').exists():
                return
            i, = d.index[d.annotation_id==r.query]
            x = pixels[i]
            im = cv2.imdecode(np.frombuffer(z.read(d.path[i]),np.uint8),0)
            f,cam,drop = maps(net,best,x,best['meta']['labels'].index(r.predicted))
            att = attention(din,im)
            cam6 = cv2.resize(cam,(6,6),interpolation=cv2.INTER_LINEAR)
            att6 = cv2.resize(att,(6,6),interpolation=cv2.INTER_AREA)
            def effect(m):
                return drop.flatten()[np.argsort(m,axis=None)[-6:]].mean()
            results.append([r.query,effect(cam6),effect(att6),drop.mean(),drop.max(),
                            (drop>0).mean()])
            raw.append((f,cam,att,drop))
            gray = cv2.cvtColor(cv2.resize(x,(144,144)),cv2.COLOR_GRAY2BGR)
            panels.append(np.hstack([gray,tile(f),tile(cam),tile(att),tile(drop)]))
    assert cv2.imwrite(str(folder/'attribution.png'),np.vstack(panels))
    np.savez(folder/'attribution.npz',**dict(zip(['feature','cam','attention','drop'],map(np.stack,zip(*raw)))))
    df = pd.DataFrame(results,columns='query cam6 attention6 all maximum fraction_positive'.split())
    df.to_csv(folder/'attribution.csv',index=False)
    print(df,df.iloc[:,1:].mean())


if __name__=='__main__':
    import sys
    run(sys.argv[1])

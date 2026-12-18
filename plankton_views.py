"""Full-specimen stochastic views and deterministic robustness comparisons."""
import math
import torch
from torch.nn import functional as F

def normalize(x):
    return (x-x.new_tensor([.485,.456,.406])[:,None,None])/x.new_tensor([.229,.224,.225])[:,None,None]


def blur(x):
    # A small separable binomial approximation to Gaussian blur.
    k=x.new_tensor([1.,4.,6.,4.,1.])/16
    return F.conv2d(F.pad(x,(2,2,2,2),mode='replicate'),(k[:,None]*k[None,:])[None,None])


def view(x,size,mode='train'):
    """Use an inverse affine grid with a bounding square that always fits."""
    n=len(x)
    device=x.device
    x=x.float()/255
    if mode=='quarter':return normalize(x.rot90(1,(-2,-1)))
    if mode=='mirror':return normalize(x.flip(-1))
    if mode=='vertical':return normalize(x.flip(-2))
    mu=x.mean((-1,-2),keepdim=True)
    if mode=='optics':
        g=torch.Generator(device=device).manual_seed(938)
        return normalize(((blur(x)-mu)*.9+mu-.035+.008*torch.randn(x.shape,device=device,generator=g)).clamp(0,1))
    if mode=='train':
        u=torch.rand((14,n),device=device)
        theta=torch.where(u[0]<.5,u[1]*2*math.pi,(u[1]*4).floor()*math.pi/2)
        flipx=(u[2]<.5).float()*2-1
        flipy=(u[3]<.5).float()*2-1
        margin=torch.where(u[4]<.6,.12*u[5],torch.zeros_like(theta))
        tx=margin*(2*u[6]-1)
        ty=margin*(2*u[7]-1)
    else:
        assert mode in ('oblique','fit','move')
        theta=x.new_full((n,),math.radians(37) if mode=='oblique' else 0.)
        flipx=flipy=torch.ones_like(theta)
        margin=torch.full_like(theta,.10 if mode=='move' else 0.)
        tx,ty=margin*.8,-margin*.8
    cos,sin=torch.cos(theta),torch.sin(theta)
    span=(cos.abs()+sin.abs())
    if mode=='fit':span.fill_(math.sin(math.radians(37))+math.cos(math.radians(37)))
    inv=span/(1-margin)
    a=cos*inv*flipx
    b=sin*inv*flipx
    c=-sin*inv*flipy
    d=cos*inv*flipy
    mat=torch.stack([a,b,-a*tx-b*ty,c,d,-c*tx-d*ty],1).reshape(n,2,3)
    grid=F.affine_grid(mat,(n,1,size,size),align_corners=False)
    y=F.grid_sample(x-mu,grid,align_corners=False,padding_mode='zeros',mode='bilinear')+mu
    if mode=='train':
        def col(i):return u[i,:,None,None,None]
        y=torch.where(col(8)<.25,blur(y),y)
        y=(y-mu)*(.9+.2*col(9))+mu+(col(10)-.5)*.08
        y=y+torch.randn_like(y)*(.012*col(11))*(col(12)<.5)
    return normalize(y.clamp(0,1))

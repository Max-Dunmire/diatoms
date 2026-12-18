"""Paired full-augmentation comparisons on grouped validation. Run from the stage."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import phase2 as p
import baseline_trial as b
import plankton_views as views
from prepare import sha

BASE=p.model_for
TRANSFORM=p.transform
RUNS=Path('runs')
SIZES={'res':96,'conv':224,'dino':224}
TURNS=('quarter','oblique','fit','mirror','vertical','move','optics')


def backbone(key,pretrained):
    if key=='res':
        return BASE(dict(init='imagenet',arch='resnet18',stem='rgb',freeze=False),pretrained)
    if key=='dino':
        return b.DinoClassifier(dict(blocks=12),pretrained)
    return b.architectures.build(dict(arch='convnext_tiny',weights='IMAGENET1K_V1'),pretrained)


def encoder(net,key):
    if key=='dino':return net.encoder
    if key=='res':net.fc=torch.nn.Identity()
    else:net.classifier[-1]=torch.nn.Identity()
    return net


def build(c,pretrained=False):
    k=c['key']
    net=backbone(k,pretrained)
    if pretrained and c['stage']!='direct':
        f=RUNS/c['ssl']/c['file']
        assert sha(f)==c['ssl_sha']
        ck=torch.load(f,map_location='cpu',weights_only=True)
        assert ck['key']==k and ck['stage']==c['stage']
        if k=='dino':net.encoder.load_state_dict(ck['model'])
        else:
            missing=net.load_state_dict(ck['model'],strict=False)
            tag='fc' if k=='res' else 'classifier.2'
            assert set(missing.missing_keys)=={tag+'.weight',tag+'.bias'} and not missing.unexpected_keys
    return net


def transform(x,c,meta,augment=False):
    if augment:return views.view(x,c['resolution'])
    return TRANSFORM(x,c,meta,False)


def setup(key,pct):
    size=SIZES[key]
    p.TABLE=Path('manifests/nested.csv.gz' if pct==10 else 'manifests/active.csv.gz')
    p.META=Path('manifests/nested.json' if pct==10 else f'manifests/active-{size}.json')
    p.CACHE=Path(f'data/crops-{size}.npy')
    p.model_for=build
    p.transform=transform
    meta=json.loads(p.META.read_text())
    assert meta['size']==size and meta['protocol']=='parent-v1-cal12'
    assert sha(p.TABLE)==meta['manifest_sha'] and sha(p.CACHE)==meta['cache_sha']
    return meta


@torch.inference_mode()
def robustness(folder,net,c,meta):
    if (folder/'robust.npz').exists():return
    x,y,d=p.dataset(meta,'val','cuda')
    clean=np.load(folder/'validation.npz')
    assert np.array_equal(clean['specimen'],d.annotation_id) and np.array_equal(clean['truth'],y.cpu().numpy())
    # Same deterministic subset for every model. Balance the computation over all parent images.
    idx=np.sort(np.random.default_rng(437).choice(len(x),3072,replace=False))
    assert d.iloc[idx].parent.nunique()==d.parent.nunique() or d.iloc[idx].parent.nunique()>=40
    x=x[idx]
    out=dict(ids=d.annotation_id.to_numpy()[idx],truth=y.cpu().numpy()[idx],clean=clean['logits'][idx])
    net.eval()
    for mode in TURNS:
        if p.STOP.exists():raise SystemExit(2)
        with torch.autocast('cuda'):
            z=torch.cat([net(views.view(t.cuda(),c['resolution'],mode)).float() for t in x.split(c['batch'])])
        assert torch.isfinite(z).all()
        out[mode]=z.cpu().numpy()
    np.savez_compressed(folder/'robust.npz',**out)


def trial(key,stage,pct):
    assert pct==100 or key=='res'
    meta=setup(key,pct)
    name=f'W-{key}-{stage}-{pct}'
    folder=RUNS/name
    c=p.RECIPES['P2-00']|p.RECIPES['P2-06']
    c.update(recipe=name,seed=42,key=key,stage=stage,percent=pct,resolution=SIZES[key],
             augment='plankton_views',code={f:sha(Path(f)) for f in ('plankton_trial.py','plankton_views.py',
             'baseline_trial.py','phase2.py','prepare.py','metrics.py','architectures.py','ssl_pool.py')})
    if key=='conv':c.update(arch='convnext_tiny',lr=.0003)
    if key=='dino':c.update(arch='dinov2_small',init='dinov2',lr=1e-5,head_lr=.001,batch=128)
    if stage!='direct':
        c['ssl']=f'W-{key}-'+('localssl' if stage=='local' else 'ssl')
        c['file']=stage+'.pt'
        c['ssl_sha']=sha(RUNS/c['ssl']/c['file'])
    if not (folder/'validation.json').exists():
        p.run(folder,c,meta,False,None)
        if p.STOP.exists():raise SystemExit(2)
        p.evaluate(folder,'val')
    net,ck=p.load_best(folder,'cuda')
    assert ck['config']==c and ck['meta']==meta
    robustness(folder,net,c,meta)


def archived(key):
    meta=setup(key,100)
    folder=RUNS/f'W-{key}-old-100'
    raw=Path('original')/key
    ck=torch.load(raw/'best.pt',weights_only=True,map_location='cpu')
    assert ck['meta']['labels']==meta['labels'] and ck['config']['augment']=='quarter'
    net=backbone(key,False).cuda()
    net.load_state_dict(ck['model'])
    folder.mkdir(exist_ok=True)
    (folder/'validation.npz').write_bytes((raw/'validation.npz').read_bytes())
    p.save(folder/'original.json',dict(best=sha(raw/'best.pt'),epoch=ck['epoch'],validation=sha(raw/'validation.npz')))
    robustness(folder,net,dict(batch=ck['config']['batch'],resolution=SIZES[key]),meta)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('key',choices=SIZES)
    parser.add_argument('stage',choices=['direct','external','both','local','old'])
    parser.add_argument('pct',type=int,choices=[10,100])
    args=parser.parse_args()
    if p.STOP.exists():raise SystemExit(2)
    if args.stage=='old':archived(args.key)
    else:trial(args.key,args.stage,args.pct)

"""Stage an isolated B2/B3 runner using the exact P5-C data and training loop."""
import os
from pathlib import Path
from shutil import copyfile

src = Path('data/p5c')
dst = Path('data/baselines')
hf, = Path('data/huggingface/hub/models--facebook--dinov2-small/snapshots').iterdir()


def stage(original, name, link=False):
    target = dst/name
    target.parent.mkdir(parents=True, exist_ok=True)
    if link:
        if not target.exists():
            os.link(original.resolve(), target)
        assert original.samefile(target)
    else:
        copyfile(original, target)


for name in ['architectures.py','grouped.py','metrics.py','prepare.py','bundle.py',
             'configs/recipes.json','control.json','runs/P2-00-d100v1-s42/smoke/smoke.json',
             'manifests/active.csv.gz','manifests/active-224.json','data/crops-224.npy']:
    stage(src/name, name, name.endswith('.npy'))
stage(Path('data/deit-small.safetensors'), 'data/deit-small.safetensors', True)
for name in ('config.json','model.safetensors'):
    stage(hf/name, 'data/dino/'+name, True)

# Keep the archived trainer unchanged. Fail if any insertion point changes.
code = (src/'phase2.py').read_text()
edits = {
    'x = x.float()/255': '''x = x.float()/255
    if augment and c.get('contrast'):
        mean = x.mean((-2,-1), keepdim=True)
        factor = 1 + (torch.rand(len(x),1,1,1,device=x.device)*2-1)*c['contrast']
        x = ((x-mean)*factor+mean).clamp(0,1)''',
    'for idx in torch.randperm(len(y),generator=gen).split': '''if c.get('balanced'):
            labels = y.cpu()
            probs = torch.bincount(labels)[labels].double().reciprocal()
            order = torch.multinomial(probs,len(labels),replacement=True,generator=gen)
        else:
            order = torch.randperm(len(y),generator=gen)
        for idx in order.split''',
    'loss = nn.functional.cross_entropy(net(b),y[idx],weight=weights)': '''if c['loss']=='focal':
                    ce = nn.functional.cross_entropy(net(b),y[idx],reduction='none')
                    loss = ((1-ce.neg().exp()).pow(c['gamma'])*ce).mean()
                else:
                    loss = nn.functional.cross_entropy(net(b),y[idx],weight=weights)''',
    'filter(lambda p:p.requires_grad,net.parameters())': '''net.groups(c) if hasattr(net,'groups') else filter(lambda p:p.requires_grad,net.parameters())''',
}
for before, after in edits.items():
    assert code.count(before)==1
    code = code.replace(before, after)
(dst/'phase2.py').write_text(code)
stage(Path('baseline_trial.py'), 'baseline_trial.py')
# Separate entry point keeps the first screen's source and config hashes intact.
base=(dst/'baseline_trial.py').read_text()
marker="        'B3-CE':conv,"
assert base.count(marker)==1
(dst/'stable_trial.py').write_text(base.replace(marker,marker+"\n        'B3-Stable':dict(conv,lr=.0003),"))

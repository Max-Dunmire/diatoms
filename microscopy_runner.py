"""Construct a matched C/E runner from the pinned D pilot, retaining the original code."""
from pathlib import Path
from prepare import sha
import json

ROOT=Path('data/transfer')
OUT=Path('reports/transfer')

def stage():
    pilot=ROOT/'ssl_pilot.py'
    assert sha(pilot)==json.loads((OUT/'runner.json').read_text())['ssl_pilot.py']
    digest=json.loads((OUT/'brightfield.json').read_text())['pixel_sha']
    src=pilot.read_text()
    def replace(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    replace("assert path in ('D','F')","assert path in ('C','E')")
    replace("cfg=dict(SCHEDULE,path=path,pixels=EXPECTED",f"""micro=Path('brightfield.npy')
    assert sha(micro)=='{digest}'
    cfg=dict(SCHEDULE,path=path,pixels=sha(micro),switch_after=6 if path=='E' else None,
             second_pixels=EXPECTED if path=='E' else None""")
    replace("    encoder=resnet18(weights='IMAGENET1K_V1' if path=='D' and not last.exists() else None)", """    diatoms=x
    bright=torch.from_numpy(np.load(micro)).unsqueeze(1).cuda()
    assert bright.shape==(1393,1,96,96) and bright.dtype==torch.uint8
    encoder=resnet18(weights='IMAGENET1K_V1' if not last.exists() else None)""")
    replace("    phase2.save(dst/'config.json',cfg)", """    elif path=='E':
        shared=ROOT/'SSL-C'/'half.pt'
        ck=torch.load(shared,map_location='cpu',weights_only=False)
        assert ck['config']==dict(cfg,path='C',switch_after=None,second_pixels=None)
        assert len(ck['history'])==6
        phase2.restore(ck,net,opt,sched,scaler,gen)
        history=ck['history']
        del ck
    phase2.save(dst/'config.json',cfg)""")
    replace("        for ids in torch.randperm(len(x),generator=gen).split(cfg['batch']):", """        is_micro=path=='C' or epoch<=6
        x=bright if is_micro else diatoms
        order=torch.randperm(len(diatoms),generator=gen)
        if is_micro:order=microscopy_order(len(x),len(diatoms),epoch)
        for ids in order.split(cfg['batch']):""")
    replace("loss=float(sum(losses)/len(x))","source='brightfield' if is_micro else 'diatoms',loss=float(sum(losses)/len(diatoms))")
    replace("        exported(dst)", """        if epoch==6:
            import shutil
            shutil.copyfile(last,dst/'half.pt')
        exported(dst)""")
    replace("if path in ('B','D') else","if path in ('B','C','D','E') else")
    replace("choices=list('ABDF')","choices=list('CE')")
    replace("def pretrain(path):",'''def microscopy_order(n,total,epoch):
    # New random permutation each cycle. Exclude the last unfinished batch from
    # the first positions in the next cycle so a crop cannot be its own negative.
    generator=torch.Generator().manual_seed(42000+epoch)
    order=[]
    while len(order)<total:
        ids=torch.randperm(n,generator=generator).tolist()
        k=len(order)%256
        if k:
            avoid=set(order[-k:])
            ids=[i for i in ids if i not in avoid]+[i for i in ids if i in avoid]
        order.extend(ids)
    return torch.tensor(order[:total])


def pretrain(path):''')
    target=ROOT/'ssl_microscopy.py'
    if target.exists():assert target.read_text()==src
    else:target.write_text(src)
    print(sha(target))

if __name__=='__main__':stage()

"""Audit complete pilot exports locally, without fitting or evaluating any new weights."""
from pathlib import Path
import json,sys
import torch
from prepare import sha
from phase2 import load_best

ROOT=Path('data/transfer')
def read(p):
    return json.loads(p.read_text())

def audit(name):
    d=ROOT/'runs'/name
    inv=read(d/'SHA256')
    assert all(Path(f).name==f and sha(d/f)==h for f,h in inv.items())
    if name.startswith('probe'):return
    cfg=read(d/'config.json')
    hist=read(d/'history.json')
    assert len(hist)==12 and [r['epoch'] for r in hist]==list(range(1,13))
    runner='ssl_microscopy.py' if cfg['path'] in 'CE' else 'ssl_pilot.py'
    assert cfg['runner']==sha(ROOT/runner) and cfg['trainer']==sha(ROOT/'phase2.py')
    # Only load locally owned, checksum-verified snapshots with the training RNG state.
    ck=torch.load(d/'last.pt',map_location='cpu',weights_only=False)
    assert ck['history']==hist and ck['config']==cfg and ck['scheduler']['last_epoch']==12
    assert ck['optimizer']['state'] and ck['cuda'] and ck['scaler'] and ck['sampler'].numel()
    if name.startswith('SSL'):
        assert all(r['steps']==162 for r in hist)
        stage=torch.load(d/'encoder-12.pt',map_location='cpu',weights_only=True)
        assert stage['config']==cfg and stage['epoch']==12
        assert all(torch.equal(ck['model']['0.'+k],v) for k,v in stage['model'].items())
        if name!='SSL-E':
            half=torch.load(d/'encoder-6.pt',map_location='cpu',weights_only=True)
            assert half['epoch']==6 and half['config']==cfg
        if name in ['SSL-C','SSL-E']:
            shared=torch.load(ROOT/'runs/SSL-C/half.pt',map_location='cpu',weights_only=False)
            assert shared['history']==hist[:6] and shared['scheduler']['last_epoch']==6
            assert [r['source'] for r in hist]==['brightfield']*6+(['diatoms'] if name=='SSL-E' else ['brightfield'])*6
            if name=='SSL-C':assert all(torch.equal(shared['model']['0.'+k],v) for k,v in half['model'].items())
    else:
        assert all(r['batches']==17 for r in hist)
        _,best=load_best(d,'cpu')
        assert best['config']==cfg and best['epoch']==read(d/'validation.json')['epoch']
    return dict(seconds=sum(r['seconds'] for r in hist),skips=sum(r['skipped'] for r in hist),
                peak_bytes=max(r['peak_bytes'] for r in hist),inventory=sha(d/'SHA256'))

if __name__=='__main__':
    for n in sys.argv[1:]:
        if Path('overnight/STOP').exists():break
        print(n,audit(n),flush=True)

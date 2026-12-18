"""Use a verified, matching CPU reference when replaying exported GPU weights."""
from pathlib import Path
import numpy as np
import torch
import json
from prepare import sha
from phase2 import model_for,fixed_scores

def cpu_load(run):
    root=Path('reports')/run.name
    info=json.loads((root/'cpu_replay.json').read_text())
    assert sha(run/'best.pt')==info['sha256']
    b=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    assert b['epoch']==info['epoch']
    cfg=b['config']
    assert b['meta']['protocol']=='parent-v1-cal12'
    if cfg['arch']=='resnet18':
        net=model_for(cfg)
    else:
        from architectures import build
        net=build(cfg)
    net.load_state_dict(b['model'])
    replay=fixed_scores(net,b['fixed'],cfg,b['meta'])
    reference=torch.from_numpy(np.load(root/'reference.npy'))
    torch.testing.assert_close(replay,reference,atol=.001,rtol=.001)
    return net.eval(),b

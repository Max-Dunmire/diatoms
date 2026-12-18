"""Independent CPU fixed-batch replay alongside the original GPU reference."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import phase2
from prepare import sha

def replay(folder):
    b=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    cfg=json.loads((folder/'config.json').read_text())
    assert b['config']==cfg
    if cfg['arch']=='resnet18':
        net=phase2.model_for(cfg)
    else:
        from architectures import build
        net=build(cfg)
    net.load_state_dict(b['model'])
    z=phase2.fixed_scores(net,b['fixed'],cfg,b['meta'])
    gpu=b['scores']
    return z,dict(sha256=sha(folder/'best.pt'),epoch=b['epoch'],
                  max_gpu_gap=(gpu-z).abs().max().item(),
                  gpu_mismatches=int((~torch.isclose(z,gpu,atol=.001,rtol=.001)).sum()),
                  gpu_top3_matches=int((gpu.topk(3).indices==z.topk(3).indices).all(1).sum()))

if __name__=='__main__':
    folder=Path(sys.argv[1])
    z,info=replay(folder)
    if sys.argv[2]=='save':
        np.save('reference.npy',z.numpy())
    else:
        p=Path('reports')/folder.name
        reference=torch.from_numpy(np.load(p/'reference.npy'))
        torch.testing.assert_close(z,reference,atol=.001,rtol=.001)
        info['max_cpu_gap']=(z-reference).abs().max().item()
        (p/'cpu_replay.json').write_text(json.dumps(info,indent=2))
    print(info)

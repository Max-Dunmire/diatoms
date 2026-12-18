"""Verify GPU fixed references in a fresh process with the original tolerance."""
from pathlib import Path
import json,sys
import torch
import phase2 as p
import plankton_trial as pt
from prepare import sha

def gpu(folder):
    cfg=json.loads((folder/'config.json').read_text())
    for name,h in cfg['code'].items():assert sha(Path(name))==h
    checksum=json.loads((folder/'SHA256').read_text())['best.pt']
    assert sha(folder/'best.pt')==checksum
    p.model_for=pt.build
    net,b=p.load_best(folder,'cuda')
    assert b['config']==cfg
    z=p.fixed_scores(net,b['fixed'],cfg,b['meta'])
    assert torch.isfinite(z).all()
    torch.testing.assert_close(z,b['scores'],atol=.001,rtol=.001)
    return dict(run=folder.name,weight=checksum,max_gap=(z-b['scores']).abs().max().item(),
                identical_top3=int((z.topk(3).indices==b['scores'].topk(3).indices).all(1).sum()),
                gpu=torch.cuda.get_device_name(),count=z.numel())

if __name__=='__main__':
    for name in sys.argv[1:]:
        print(json.dumps(gpu(Path('runs')/name)),flush=True)

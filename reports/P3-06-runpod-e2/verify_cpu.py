"""Compare CPU to CPU on the same fixed inputs. Keep GPU logits intact."""
from pathlib import Path
import json
import numpy as np
import torch
import phase2 as p
from prepare import sha
root=Path('runs/P3-06-d100v1-s42')
b=torch.load(root/'best.pt',map_location='cpu',weights_only=True)
c=b['config']
assert c==json.loads((root/'config.json').read_text())
assert all(sha(Path(f))==h for f,h in c['code'].items())
assert sha(Path('grouped.py'))==c['grouped_sha']
net=p.model_for(c)
net.load_state_dict(b['model'])
v=p.fixed_scores(net,b['fixed'],c,b['meta'])
ref=torch.from_numpy(np.load(root/'runpod-cpu.npy'))
torch.testing.assert_close(v,ref,rtol=.001,atol=.001)
print('CPU absolute maximum',float((v-ref).abs().max()))
print('GPU absolute maximum',float((v-b['scores']).abs().max()))
print('Top-1 matches',int((v.argmax(1)==b['scores'].argmax(1)).sum()))
print('Top-3 lists match',int((v.topk(3).indices==b['scores'].topk(3).indices).all(1).sum()))

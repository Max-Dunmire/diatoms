"""Verify an exported head on CPU without optimizer updates or access to a T4."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import torch
from probe import make_head, features
from prepare import sha
import hashlib
from metrics import metrics


@torch.inference_mode()
def replay(ck,validation):
    head = make_head(ck['cfg']['head'],ck['best']['scores'].shape[1])
    head.load_state_dict(ck['best']['model'])
    logits = head.eval()((validation-ck['mean'])/ck['std'].clamp_min(1e-6))
    torch.testing.assert_close(logits,ck['best']['scores'],atol=1e-4,rtol=1e-4)


def verify(root,folder):
    ck = torch.load(folder/'last.pt',weights_only=True,map_location='cpu')
    cfg = ck['cfg']
    assert cfg['cache']==root.name and cfg['code']==sha(Path('probe.py'))
    train,val,x,v = features(root,cfg['percent'])
    assert cfg['train_count']==len(train)
    assert cfg['train_ids']==hashlib.sha256(train.annotation_id.to_numpy().tobytes()).hexdigest()
    j = ['cls','mean','masked'].index(cfg['rep'])
    std,mu = torch.std_mean(torch.from_numpy(x[:,j]),dim=0)
    torch.testing.assert_close(ck['mean'],mu)
    torch.testing.assert_close(ck['std'],std)
    replay(ck,torch.from_numpy(v[:,j]))
    meta = json.loads(Path('manifests/parent-train-v1.json').read_text())
    labels = pd.Index(meta['labels'])
    if cfg['percent']==100:
        assert train.species.value_counts().loc[labels].tolist()==meta['counts']
    report = json.loads((folder/'metrics.json').read_text())
    assert report['cfg']==cfg and report['history']==ck['history']
    assert [h['epoch'] for h in ck['history']]==list(range(1,len(ck['history'])+1))
    best = max(ck['history'],key=lambda h:h['macro_f1'])
    assert best['epoch']==report['selected']==ck['best']['epoch']
    with np.load(folder/'validation.npz') as f:
        for key,target in [('specimen',val.annotation_id),('source',val.image_id),
                           ('truth',labels.get_indexer(val.species)),('logits',ck['best']['scores'].numpy())]:
            np.testing.assert_array_equal(f[key],target)
        m = metrics(f['truth'],f['logits'],meta['counts'])
        assert m==report['metrics'] and m['macro_f1']==best['macro_f1']==ck['best']['f1']
    print(folder.name,len(ck['history']),best['epoch'],best['macro_f1'],sha(folder/'last.pt'))


if __name__=='__main__':
    verify(*map(Path,sys.argv[1:]))

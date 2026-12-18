"""Time crop-to-logits in fresh processes without retrieval or reference decoding."""
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
import zipfile


def worker(size,blend):
    import numpy as np
    import pandas as pd
    import torch
    from blend_model import decode,tensor
    from deployment_model import cpu_load
    from prepare import ARCHIVE
    from resolution_cache import CONTROL,ROOT
    from transformers import AutoModel
    from torch import nn
    torch.set_num_threads(2)
    run=CONTROL if size==96 else ROOT/f'runs/P5-C-{size}-d100v1-s42'
    cnn,checkpoint=cpu_load(run)
    labels=checkpoint['meta']['labels']
    del checkpoint
    cfg=json.loads((Path('reports')/('convnext-blend' if size==96 else f'convnext-{size}-blend')/'config.json').read_text())
    assert labels==cfg['labels']
    models=[cnn]
    heads=[]
    if blend:
        dino=AutoModel.from_pretrained('data/baselines/data/dino',local_files_only=True).eval()
        models.append(dino)
        for folder in cfg['heads']:
            state=torch.load(Path(folder)/'last.pt',map_location='cpu',weights_only=False)
            head=nn.Sequential(nn.Linear(384,256),nn.GELU(),nn.Linear(256,101)).eval()
            head.load_state_dict(state['best']['model'])
            models.append(head)
            heads.append((head,state['mean'],state['std'].clamp_min(1e-6)))
    a,b=cfg['temperatures'][:2]
    df=pd.read_csv('manifests/parent-train-v1.csv.gz').query("split=='val'").sample(33,random_state=42)
    times=[]
    with zipfile.ZipFile(ARCHIVE) as archive,torch.inference_mode():
        for path in df.path:
            blob=archive.read(path)
            start=time.perf_counter()
            gray=decode(blob)
            x=tensor(gray,size)
            scores=cnn(x)/a
            if blend:
                z=dino(pixel_values=x if size==224 else tensor(gray,224)).last_hidden_state[:,0]
                scores=.5*(scores+torch.stack([h((z-m)/s) for h,m,s in heads]).mean(0)/b)
            scores.topk(5)
            times.append((time.perf_counter()-start)*1000)
            assert torch.isfinite(scores).all()
    print(json.dumps(dict(size=size,blend=blend,median_ms=np.median(times[3:]),p95_ms=np.quantile(times[3:],.95),
        peak_process_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        weight_mib=sum(p.nbytes for m in models for p in m.parameters())/2**20)))


if __name__=='__main__':
    if len(sys.argv)>1:
        worker(int(sys.argv[1]),bool(int(sys.argv[2])))
    else:
        import pandas as pd
        rows=[]
        for size in (96,160,224):
            for mode in (0,1):
                if Path('overnight/STOP').exists():sys.exit(1)
                result=subprocess.check_output([sys.executable,__file__,str(size),str(mode)],text=True)
                print(result,flush=True)
                rows.append(json.loads(result))
        pd.DataFrame(rows).to_csv('reports/baselines/latency.csv',index=False)

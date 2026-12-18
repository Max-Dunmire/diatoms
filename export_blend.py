"""Create a local-only bundle with no validation, calibration or test images."""
from pathlib import Path
import json
import shutil
import zipfile
import numpy as np
import torch
from preview import index
from frozen import MODEL,REV
from prepare import ARCHIVE,sha
from deployment_model import cpu_load
from blend_model import digest

def export(dest,recipe="blend"):
    if dest.exists():raise FileExistsError(dest)
    dest.mkdir(parents=True)
    cfg=json.loads((Path('reports')/recipe/'config.json').read_text())
    run=Path(cfg.get('cnn') or cfg['resnet'])
    net,b=cpu_load(run)
    assert sha(run/'best.pt')==cfg['weights'][run.name]
    assert b['meta']['labels']==cfg['labels']
    heads=[]
    for name in cfg['heads']:
        p=Path(name)
        assert sha(p/'last.pt')==cfg['weights'][p.name]
        ck=torch.load(p/'last.pt',map_location='cpu',weights_only=True)
        assert ck['cfg']['head']=='mlp' and ck['cfg']['rep']=='cls' and ck['cfg']['percent']==100
        heads.append(dict(model=ck['best']['model'],mean=ck['mean'],std=ck['std']))
    torch.save(dict(cnn=net.state_dict(),heads=heads),dest/'models.pt')
    root=Path('data/features')/ck['cfg']['cache']
    data,features=index(root)
    assert data.annotation_id.is_unique and set(data.grouped)=={'train'}
    labels=cfg['labels']
    taxonomy={}
    for label in labels:
        rows=data[data.species==label]
        assert rows.genus.nunique()==rows.type.nunique()==1
        taxonomy[label]=dict(genus=rows.genus.iloc[0],morphology=rows.type.iloc[0])
    info=dict(arch=b['config']['arch'],recipe=recipe,labels=labels,temperatures=cfg['temperatures'],encoder=MODEL,revision=REV,
              hashes=cfg['weights'],taxonomy=taxonomy,links=json.loads(Path('reports/guide-links.json').read_text()),
              threshold=None,review='always',version=1,features=root.name)
    (dest/'model.json').write_text(json.dumps(info,indent=2))
    np.savez(dest/'bank.npz',ids=data.annotation_id.to_numpy(),features=features.numpy(),
             classes=data.species.map({s:i for i,s in enumerate(labels)}).to_numpy())
    with zipfile.ZipFile(ARCHIVE) as archive,zipfile.ZipFile(dest/'references.zip','w') as refs:
        for row in data.itertuples():
            refs.writestr(str(row.annotation_id)+'.png',archive.read(row.path))
    enc=Path('data/huggingface/hub')/('models--'+MODEL.replace('/','--'))/'snapshots'/REV
    (dest/'encoder').mkdir()
    for f in ('model.safetensors','config.json'):
        shutil.copyfile(enc/f,dest/'encoder'/f)
    for f in ('blend_model.py','local_review.py','review.html','MODEL_CARD.md'):
        shutil.copyfile(f,dest/f)
    rule=Path('reports')/recipe/'shortlists/thresholds.json'
    if recipe=='convnext-blend' and rule.is_file():
        shutil.copyfile(rule,dest/'thresholds.json')
    shutil.copyfile('review-requirements.txt',dest/'requirements.txt')
    hashes={str(p.relative_to(dest)):digest(p) for p in dest.rglob('*') if p.is_file()}
    (dest/'SHA256').write_text(json.dumps(hashes,indent=2))
    print(len(data),'training references',len(info['links']),'guide links')

if __name__=='__main__':
    import sys
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('dest',type=Path)
    parser.add_argument('--recipe',choices=['blend','convnext-blend'],default='blend')
    export(**vars(parser.parse_args()))

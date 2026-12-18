"""Versioned local evaluation bundle. No images or external redistribution."""
import json
from pathlib import Path
import shutil
import sys
import pandas as pd
from prepare import sha

def package(run,root):
    name=run.name
    score=Path('reports')/name/'confidence/results.json'
    m=json.loads(score.read_text())
    assert m['weights']==sha(run/'best.pt') and m['run']==name
    target=Path('data')/('review-v1-'+name)
    dest=target.with_suffix('.staging')
    if dest.exists() or target.exists():
        raise FileExistsError(target)
    dest.mkdir()
    for path in ['phase2.py','prepare.py','metrics.py','assistant.py','preview.py','frozen.py',
            'configs/recipes.json','manifests/parent-train-v1.json','MODEL_CARD.md',str(run/'best.pt'),
            str(score),str(root/'meta.json')]:
        out=dest/path
        out.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,out)
    config=json.loads((run/'config.json').read_text())
    for path,h in config['code'].items():
        assert sha(dest/path)==h
    labels=json.loads((dest/'manifests/parent-train-v1.json').read_text())['labels']
    data=pd.read_csv('manifests/parent-train-v1.csv.gz')
    genus={s:sorted(data.loc[data.species==s,'genus'].unique()) for s in labels}
    manifest=dict(version=1,model=name,labels=labels,observed_genera=genus,
        display_genus='first token of species name',transform='prepare.resize then phase2.transform',
        config=config,temperature=m['temperature'],calibration='exploratory only',
        threshold=None,review='always',index_key=root.name,
        requires_local_files_for_retrieval=['data/ude.zip','manifests/d100-v1.csv.gz',
            'manifests/parent-train-v1.csv.gz',str(root/'train-*.npz'),'cached pinned DINOv2 weights'])
    (dest/'bundle.json').write_text(json.dumps(manifest,indent=2))
    hashes={str(p.relative_to(dest)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    (dest/'SHA256').write_text(json.dumps(hashes,indent=2))
    dest.rename(target)
    print(target,sha(target/'SHA256'))
    verify(target)

def verify(root):
    hashes=json.loads((root/'SHA256').read_text())
    for p,h in hashes.items():
        assert sha(root/p)==h
    print('Verified',len(hashes),'files')

if __name__=='__main__':
    if sys.argv[1]=='verify':
        verify(Path(sys.argv[2]))
    else:
        package(Path(sys.argv[1]),Path(sys.argv[2]))

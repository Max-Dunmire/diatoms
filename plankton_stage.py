"""Stage training and grouped validation only. No final-test or calibration pixels."""
from pathlib import Path
import shutil,json,os
import numpy as np
import pandas as pd
from plankton_fetch import sha
SRC=Path('data/baselines')
ROOT=Path('data/plankton/stage')

def link(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.exists():os.link(src.resolve(),dst)
    assert src.samefile(dst)

def main():
    ROOT.mkdir(parents=True,exist_ok=True)
    for file in ('phase2.py','baseline_trial.py','architectures.py','prepare.py','metrics.py','grouped.py',
                 'configs/recipes.json','control.json','manifests/active.csv.gz','manifests/active-224.json',
                 'data/dino/config.json','runs/P2-00-d100v1-s42/smoke/smoke.json'):
        dest=ROOT/file
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(SRC/file,dest)
    # ResNet.groups is an integer. Only the DINO wrapper defines an optimizer method.
    trainer=ROOT/'phase2.py'
    code=trainer.read_text()
    assert code.count("hasattr(net,'groups')")==1
    trainer.write_text(code.replace("hasattr(net,'groups')","callable(getattr(net,'groups',None))"))
    for file in ('data/dino/model.safetensors','data/crops-224.npy'):
        link(SRC/file,ROOT/file)
    for file in ('ssl_pool.py','plankton_trial.py','plankton_views.py','plankton_queue.py'):
        if Path(file).exists():shutil.copyfile(file,ROOT/file)
    active=ROOT/'manifests/active.csv.gz'
    meta=json.loads((ROOT/'manifests/active-224.json').read_text())
    assert sha(active)==meta['manifest_sha']
    assert sha(ROOT/'data/crops-224.npy')==meta['cache_sha']
    df=pd.read_csv(active)
    assert set(df.split)=={'train','val'} and df.groupby('parent').split.nunique().max()==1
    ids=df.query("split=='train'").index.to_numpy()
    assert len(ids)==41352
    np.save(ROOT/'data/ssl-rows.npy',ids)
    full=json.loads(Path('manifests/parent-train-v1.json').read_text())
    assert full['manifest_sha']==meta['original_manifest']==sha(Path('manifests/parent-train-v1.csv.gz'))
    src=pd.read_csv('manifests/parent-train-v1.csv.gz')
    idx=src.index[src.split.isin(['train','val'])]
    assert df.equals(src.loc[idx,df.columns].reset_index(drop=True))
    cache=Path('data/d100-v1-96.npy')
    assert sha(cache)==full['cache_sha']
    dest=ROOT/'data/crops-96.npy'
    if not dest.exists():np.save(dest,np.load(cache,mmap_mode='r')[idx])
    assert np.array_equal(np.load(dest,mmap_mode='r')[ids],np.load('data/transfer/unlabeled.npy',mmap_mode='r'))
    small=dict(full,manifest_sha=sha(active),size=96,cache_sha=sha(dest),original_manifest=full['manifest_sha'])
    (ROOT/'manifests/active-96.json').write_text(json.dumps(small,indent=2))
    downstream=pd.read_csv('data/transfer/downstream.csv.gz')
    keep=df.annotation_id.isin(downstream.annotation_id)
    assert df[keep].query("split=='train'").shape[0]==4137
    assert df[keep].query("split=='val'").shape[0]==10755
    sub=df.copy()
    sub.loc[~keep,'split']='excluded'
    out=ROOT/'manifests/nested.csv.gz'
    sub.to_csv(out,index=False,compression=dict(method='gzip',mtime=0))
    (ROOT/'manifests/nested.json').write_text(json.dumps(dict(small,manifest_sha=sha(out)),indent=2))
    for name in ['whoi','life']:
        meta_path=Path('reports/plankton')/(name+'-audit.json')
        if meta_path.exists():
            link(ROOT.parent/(name+'.u8'),ROOT/'data'/(name+'.u8'))
            shutil.copyfile(meta_path,ROOT/'data'/meta_path.name)
    print('Train and validation aligned',len(df),len(ids),len(downstream))

if __name__=='__main__':main()

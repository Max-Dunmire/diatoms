"""Build a matched, native-resolution grouped train/val cache for P5-C."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import cv2
import numpy as np
import pandas as pd
from prepare import ARCHIVE, sha

BASE = Path('data/runpod-p306')
CONTROL = BASE/'runs/P4-02-d100v1-s42'
ROOT = Path('data/p5c')


def build(size):
    original = Path('manifests/parent-train-v1.csv.gz')
    meta = json.loads(Path('manifests/parent-train-v1.json').read_text())
    assert sha(original) == meta['manifest_sha'] and cv2.__version__ == meta['opencv']
    config = json.loads((CONTROL/'config.json').read_text())
    for file, digest in {**config['code'], 'architectures.py':config['architecture_sha']}.items():
        assert sha(BASE/file) == digest
    for rel in ['phase2.py','metrics.py','prepare.py','architectures.py','grouped.py',
                'bundle.py','configs/recipes.json','runs/P2-00-d100v1-s42/smoke/smoke.json']:
        (ROOT/rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(BASE/rel,ROOT/rel)
    (ROOT/'control.json').write_text(json.dumps(config,indent=2))
    (ROOT/'manifests').mkdir(exist_ok=True)
    (ROOT/'data').mkdir(exist_ok=True)
    df = pd.read_csv(original, keep_default_na=False)
    df = df.loc[df.split.isin(['train','val']),['split','annotation_id','image_id','parent','species','path','pixel_sha256']]
    assert df.groupby('parent').split.nunique().max()==1
    assert df.split.value_counts().to_dict()=={'train':41352,'val':10755}
    assert df[df.split=='train'].species.value_counts().loc[meta['labels']].tolist()==meta['counts']
    manifest = ROOT/'manifests/active.csv.gz'
    df.drop(columns=['path','pixel_sha256']).to_csv(manifest,index=False,compression=dict(method='gzip',mtime=0))
    dst = ROOT/f'data/crops-{size}.npy'
    tmp = dst.with_suffix('.part')
    pixels = np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(len(df),size,size))
    hist = np.zeros(256,dtype=np.int64)
    with zipfile.ZipFile(ARCHIVE) as archive:
        for i,r in enumerate(df.itertuples()):
            if i%5000==0:
                print(i,flush=True)
                if Path('overnight/STOP').exists(): raise SystemExit('Stopped')
            im = cv2.imdecode(np.frombuffer(archive.read(r.path),np.uint8),0)
            assert hashlib.sha256(im.tobytes()).hexdigest()==r.pixel_sha256
            scale = size/max(im.shape)
            h,w = [max(1,round(n*scale)) for n in im.shape]
            a,b = (size-h)//2,(size-w)//2
            pixels[i].fill(round(im.mean()))
            pixels[i,a:a+h,b:b+w] = cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA)
            if r.split=='train':
                hist += np.bincount(pixels[i].ravel(), minlength=256)
    pixels.flush()
    tmp.replace(dst)
    v = np.arange(256)/255
    mean = np.average(v,weights=hist)
    meta.update(mean=mean,std=np.sqrt(hist @ ((v-mean)**2)/(hist.sum()-1)),size=size,
                original_manifest=meta['manifest_sha'],manifest_sha=sha(manifest),cache_sha=sha(dst),
                preprocessing_sha=sha(Path(__file__)))
    (ROOT/f'manifests/active-{size}.json').write_text(json.dumps(meta,indent=2))
    print(dst,meta['cache_sha'])

if __name__=='__main__':
    import sys
    size=int(sys.argv[1])
    assert size in [160,224]
    build(size)

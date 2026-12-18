"""D100 acquisition and deterministic preprocessing. Run from project root."""
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ARCHIVE = Path('data/ude.zip')
DIGEST = Path('manifests/ude.sha256')
CACHE = Path('data/d100-v1-96.npy')
TABLE = Path('manifests/d100-v1.csv.gz')
META = Path('manifests/d100-v1.json')
URL = 'https://www.kaggle.com/api/v1/datasets/download/michaelkloster/ude-diatoms-in-the-wild-2024'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def acquire():
    ARCHIVE.parent.mkdir(exist_ok=True)
    path = ARCHIVE if ARCHIVE.exists() else ARCHIVE.with_suffix('.zip.part')
    if not ARCHIVE.exists():
        with urllib.request.urlopen(URL, timeout=120) as response, path.open('wb') as out:
            shutil.copyfileobj(response, out, 2**20)
    if path.stat().st_size != 4968458460 or sha(path) != DIGEST.read_text().strip():
        raise ValueError('Archive mismatch')
    if path != ARCHIVE:
        path.replace(ARCHIVE)


def resize(im):
    h, w = im.shape
    scale = 96 / max(h, w)
    H, W = max(1, round(h * scale)), max(1, round(w * scale))
    y, x = (96-H)//2, (96-W)//2
    out = np.full((96, 96), round(im.mean()), dtype=np.uint8)
    out[y:y+H, x:x+W] = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    return out


def join(z):
    files = [p for p in z.namelist() if 'Subset_n100/' in p]
    paths = sorted(p for p in files if p.endswith('.png'))
    df = pd.DataFrame([p.split('/')[-3:] for p in paths],
                      columns=['split','label','cutout_filename'])
    df['path'] = paths
    frames = []
    for split in ('train','val','test'):
        name, = [p for p in files if p.endswith('_'+split+'.csv')]
        frames.append(pd.read_csv(z.open(name), keep_default_na=False).assign(split=split))
    df = df.merge(pd.concat(frames), on=['split','cutout_filename'], how='outer',
                  validate='1:1', indicator=True).sort_values('path').reset_index(drop=True)
    assert (df.pop('_merge') == 'both').all()
    assert df.cutout_filename.is_unique and df.annotation_id.is_unique
    for k in ('species','type','genus','image_id','annotation_id'):
        assert not df[k].isin(['','None']).any(), k
    mismatch = df[df.label != df.species]
    print('species disagreements', len(mismatch), mismatch[['label','species']].drop_duplicates().head())
    assert mismatch.empty
    counts = pd.read_csv('counts.csv', index_col=0)
    actual = pd.crosstab(df.species, df.split)
    assert actual[counts.columns[:3]].equals(counts.iloc[:,:3])
    return df, counts


def build():
    with zipfile.ZipFile(ARCHIVE) as z:
        df, counts = join(z)
        tmp = CACHE.with_suffix('.part')
        x = np.lib.format.open_memmap(tmp, mode='w+', dtype='uint8', shape=(len(df),96,96))
        rows = []
        for i,p in enumerate(df.path):
            im = cv2.imdecode(np.frombuffer(z.read(p),np.uint8),0)
            rows.append((*im.shape,hashlib.sha256(im.tobytes()).hexdigest()))
            x[i] = resize(im)
    assert len(set(rows)) == len(df)
    df[['height','width','pixel_sha256']] = rows
    x.flush()
    tmp.replace(CACHE)
    df.to_csv(TABLE,index=False,compression=dict(method='gzip',mtime=0))
    hist = sum(np.bincount(x[i].ravel(),minlength=256)
               for i in np.array_split(np.flatnonzero(df.split=='train'),100))
    values = np.arange(256)/255
    mean = np.average(values,weights=hist)
    std = np.sqrt(np.dot(hist,(values-mean)**2)/(hist.sum()-1))
    meta = dict(labels=counts.index.tolist(),counts=counts.train.tolist(),
                mean=float(mean),std=float(std),cache_sha=sha(CACHE),manifest_sha=sha(TABLE),
                archive_sha=DIGEST.read_text().strip(),opencv=cv2.__version__,
                split_sha=hashlib.sha256(df[['split','species','cutout_filename']].to_csv(index=False).encode()).hexdigest())
    META.write_text(json.dumps(meta,indent=2))
    print(len(df), mean, std, meta['split_sha'])


if __name__ == '__main__':
    if sys.argv[1:] == ['fetch']:
        acquire()
    elif sys.argv[1:] == ['build']:
        if sha(ARCHIVE) != DIGEST.read_text().strip():
            raise ValueError('Archive mismatch')
        build()
    else:
        raise SystemExit('prepare.py fetch|build')

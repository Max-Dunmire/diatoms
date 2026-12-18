"""Reserve D25-only labels for D100 novelty detection. No model inference."""
import hashlib
import json
import zipfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from prepare import ARCHIVE, TABLE, sha, DIGEST
from partitions import parent

def reserve():
    assert sha(ARCHIVE)==DIGEST.read_text().strip()
    d = pd.read_csv(TABLE)
    g = pd.read_csv('manifests/parent-v1.csv')
    assert g.annotation_id.equals(d.annotation_id)
    with zipfile.ZipFile(ARCHIVE) as z:
        paths = [n for n in z.namelist() if 'Subset_n25/' in n]
        x = pd.concat([pd.read_csv(z.open(n),keep_default_na=False)
                       for n in paths if n.endswith('.csv')],ignore_index=True)
        assert x.annotation_id.is_unique and x.cutout_filename.is_unique
        u = x[~x.species.isin(d.species)].copy()
        assert len(x)-len(u)==len(d) and set(d.annotation_id)<=set(x.annotation_id)
        assert not u.annotation_id.isin(d.annotation_id).any()
        assert not u.cutout_filename.isin(d.cutout_filename).any()
        assert not u.species.isin(['','None']).any()
        assert (u.species.str.split().str[0]==u.genus).all()
        png = {Path(n).name:n for n in paths if n.endswith('.png')}
        u['path'] = u.cutout_filename.map(png)
        assert u.path.str.split('/').str[-2].eq(u.species).all()
        def digest(p):
            im = cv2.imdecode(np.frombuffer(z.read(p),np.uint8),0)
            return hashlib.sha256(im.tobytes()).hexdigest()
        u['pixel_sha256'] = u.path.map(digest)
    assert u.pixel_sha256.is_unique and not u.pixel_sha256.isin(d.pixel_sha256).any()
    u['parent'] = parent(u.image_filename)
    u['source_split'] = u.parent.map(g.set_index('parent').grouped.to_dict()).fillna('new')
    u['shared_id'] = u.image_id.isin(d.image_id)
    u['category'] = np.where(u.genus.isin(d.species.str.split().str[0]),'known_genus','novel_genus')
    rng = np.random.default_rng(42)
    for cat,a in u.groupby('category'):
        key = 'species' if cat=='known_genus' else 'genus'
        dev,final = np.array_split(rng.permutation(sorted(a[key].unique())),2)
        u.loc[a.index,'reserve'] = np.where(a[key].isin(dev),'development','final')
    assert u.groupby('species').reserve.nunique().max()==1
    assert u[u.category=='novel_genus'].groupby('genus').reserve.nunique().max()==1
    out = Path('manifests/unknown-d100-v1.csv')
    u.sort_values('annotation_id').to_csv(out,index=False)
    summary = u.groupby(['reserve','category']).agg(species=('species','nunique'),
        crops=('species','size'),shared_image=('shared_id','sum'))
    print(sha(out),summary)
    summary.join(pd.crosstab([u.reserve,u.category],u.source_split)).to_csv('reports/unknown.csv')

if __name__=='__main__':
    reserve()

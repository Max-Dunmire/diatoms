"""Audit nested releases by annotation. Keep both novelty reserves out of training."""
import zipfile
from pathlib import Path
import pandas as pd
from frozen import source, ARCHIVE
from partitions import parent

def audit():
    d = source()
    u = pd.read_csv('manifests/unknown-d100-v1.csv')
    base = pd.concat([d,u],ignore_index=True).set_index('annotation_id')
    assert base.index.is_unique and base.pixel_sha256.is_unique
    previous = set(d.annotation_id)
    rows = []
    with zipfile.ZipFile(ARCHIVE) as z:
        for n in (50,25):
            paths = [p for p in z.namelist() if f'Subset_n{n}/' in p]
            png = {Path(p).name:p for p in paths if p.endswith('.png')}
            x = pd.concat([pd.read_csv(z.open(p),keep_default_na=False)
                           for p in paths if p.endswith('.csv')],ignore_index=True)
            assert len(png)==len(x) and x.annotation_id.is_unique and x.cutout_filename.is_unique
            assert previous <= set(x.annotation_id) <= set(base.index)
            ref = base.loc[x.annotation_id].reset_index()
            for key in ['species','image_id','cutout_filename','image_filename','bbox_x0','bbox_y0','bbox_x1','bbox_y1']:
                assert (x[key]==ref[key]).all(), key
            x['path'] = x.cutout_filename.map(png)
            assert x.path.str.split('/').str[-2].eq(x.species).all()
            x['parent'] = parent(x.image_filename)
            assert x.parent.equals(ref.parent)
            x['grouped'] = x.parent.map(d.set_index('parent').grouped.to_dict()).fillna('unassigned')
            x['reserve'] = ref.reserve.fillna('D100')
            x['eligible_train'] = (x.reserve=='D100') & (x.grouped=='train')
            added = x[~x.annotation_id.isin(previous)]
            rows.append(dict(version=n,total=len(x),species=x.species.nunique(),shared=len(previous),
                             added=len(added),added_species=added.species.nunique(),
                             development=sum(added.reserve=='development'),final=sum(added.reserve=='final'),
                             unassigned=sum(x.grouped=='unassigned'),train=sum(x.eligible_train)))
            x.to_csv(f'manifests/d{n}-audit.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
            previous = set(x.annotation_id)
    assert previous==set(base.index)
    pd.DataFrame(rows).to_csv('reports/expansion.csv',index=False)
    print(rows)

if __name__=='__main__':
    audit()

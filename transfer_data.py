"""Build isolated inputs for SSL and a matched nested-label evaluation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from prepare import CACHE,sha
from learning_curve import paths,NESTED,subset
from grouped import INFO,DATA

ROOT=Path('data/transfer')
OUT=Path('reports/transfer')


def stage():
    ROOT.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    full=json.loads(INFO.read_text())
    assert sha(DATA)==full['manifest_sha'] and sha(CACHE)==full['cache_sha']
    source=pd.read_csv(DATA,keep_default_na=False)
    assert source.groupby('parent').split.nunique().max()==1
    assert source.groupby('image_id').split.nunique().max()==1
    assert source.annotation_id.is_unique
    train=source.query("split=='train'")
    val=source.query("split=='val'")
    assert (len(train),len(val),train.parent.nunique(),val.parent.nunique())==(41352,10755,181,48)
    table,info=paths('10')
    curve=json.loads(info.read_text())
    assert sha(table)==curve['manifest_sha'] and sha(NESTED)==curve['nested_sha']
    selected=subset(source,pd.read_csv(NESTED),'10')
    nested=pd.read_csv(table,keep_default_na=False)
    assert selected[nested.columns].equals(nested)
    labeled=nested.query("split=='train'")
    assert len(labeled)==4137 and labeled.index.isin(train.index).all()
    pixels=np.load(CACHE,mmap_mode='r')
    assert pixels.shape==(len(source),96,96)
    # The only data consumed in representation learning are these training pixels.
    ssl=ROOT/'unlabeled.npy'
    np.save(ssl,pixels[train.index.to_numpy()])
    label_rows=pd.concat([labeled,val[nested.columns]])
    small=ROOT/'downstream.npy'
    np.save(small,pixels[label_rows.index.to_numpy()])
    assert np.array_equal(np.load(small,mmap_mode='r')[:len(labeled)],
                          np.load(ssl,mmap_mode='r')[train.index.get_indexer(labeled.index)])
    csv=ROOT/'downstream.csv.gz'
    label_rows.to_csv(csv,index=False,compression=dict(method='gzip',mtime=0))
    meta=dict(curve,manifest_sha=sha(csv),cache_sha=sha(small),origin_split=full['manifest_sha'],
              original_curve=curve['manifest_sha'],unlabeled_sha=sha(ssl),size=96)
    (ROOT/'downstream.json').write_text(json.dumps(meta,indent=2))
    counts=np.asarray(full['counts'])
    # Descriptive audit only. No class frequencies go to the SSL loader.
    negatives=(counts*(counts-1)).sum()/(len(train)*(len(train)-1))
    audit=dict(train=len(train),train_parents=train.parent.nunique(),labeled=len(labeled),
               val=len(val),val_parents=val.parent.nunique(),additional_unlabeled=len(train)-len(labeled),
               negative_pair_same_species=negatives,expected_same_species_per_255=255*negatives,
               supervised_ids_sha=sha(NESTED),unlabeled_sha=sha(ssl),downstream_sha=sha(small),
               metadata_sha=sha(ROOT/'downstream.json'),labeled_manifest_sha=sha(csv),
               source_sha=full['manifest_sha'],original_curve_sha=curve['manifest_sha'])
    (OUT/'inputs.json').write_text(json.dumps(audit,indent=2))
    print(audit)


if __name__=='__main__':
    stage()

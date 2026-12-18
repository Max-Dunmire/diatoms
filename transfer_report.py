"""Audit the 10% label pilot against the existing B control, with paired intervals."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from prepare import sha
from evaluate_grouped import inputs,load
from shift import grouped,bootstrap,grouped_run
from metrics import metrics
from phase2 import load_best

ROOT=Path('data/transfer')
OUT=Path('reports/transfer')


def read(path):
    return json.loads(path.read_text())


def main():
    audit=read(OUT/'inputs.json')
    meta=read(ROOT/'downstream.json')
    assert sha(ROOT/'downstream.json')==audit['metadata_sha']
    assert sha(ROOT/'downstream.csv.gz')==meta['manifest_sha']
    assert sha(ROOT/'downstream.npy')==meta['cache_sha']
    assert sha(ROOT/'unlabeled.npy')==meta['unlabeled_sha']
    rows,paired=[],[]
    d,full,y=inputs()
    assert meta['full_counts']==full['counts'] and meta['labels']==full['labels']
    source=pd.read_csv(ROOT/'downstream.csv.gz').query("split=='train'")
    ref=grouped_run('P6A-06-10-d100v1-s42')
    ctrl=read(ref/'config.json')
    assert ctrl['curve_sha']==sha(Path('learning_curve.py'))
    assert ctrl['subset_sha']==sha(Path('manifests/curve-10.json'))
    assert meta['original_curve']==read(Path('manifests/curve-10.json'))['manifest_sha']
    for mode in ('probe','tune'):
        ranks={}
        for path,stage in [('B',0),('D',6),('D',12),('C',6),('C',12),('E',12),('A',0),('F',12)]:
            tag=path if stage!=6 else path+'-half'
            runner=ROOT/('ssl_microscopy.py' if path in 'CE' else 'ssl_pilot.py')
            if mode=='probe':
                run=ROOT/'runs'/f'probe-{path}-{stage}'
                if not (run/'probe.json').exists():continue
                probe=torch.load(run/'probe.pt',map_location='cpu',weights_only=True)
                cfg=probe['config']
                assert cfg['runner']==sha(runner) and cfg['metadata']==audit['metadata_sha']
                assert cfg['path']==path and cfg['stage']==stage
                if stage:
                    assert cfg['encoder_sha']==sha(ROOT/'runs'/f'SSL-{path}'/f'encoder-{stage}.pt')
                with np.load(run/'probe.npz') as p:
                    for key,expected in [('truth',y),('source',d.image_id),('specimen',d.annotation_id)]:
                        np.testing.assert_array_equal(p[key],expected)
                    diag=read(run/'probe.json')
                    neighbors=source.set_index('annotation_id').loc[p['neighbor']]
                    assert np.isclose((neighbors.species.to_numpy()==d.species.to_numpy()).mean(),diag['nn_accuracy'])
                    m=metrics(y,p['logits'],full['counts'])
                    assert m['macro_f1']==diag['macro_f1'] and m['top3']==diag['top3']
                    rank=np.argsort(-p['logits'],axis=1,kind='stable')
                info=dict(diag)
            else:
                run=ref if path=='B' else ROOT/'runs'/f'T-{path}-{stage}-d100v1-s42'
                if not (run/'validation.json').exists():continue
                cfg=read(run/'config.json')
                for k in ['arch','stem','norm','optimizer','lr','weight_decay','batch','epochs','augment','loss','freeze','seed']:
                    assert cfg[k]==ctrl[k]
                if path!='B':
                    assert cfg['runner']==sha(runner) and cfg['trainer']==sha(ROOT/'phase2.py')
                    assert cfg['path']==path and cfg['stage']==stage
                    assert cfg['metadata']==audit['metadata_sha']
                    if stage:
                        assert cfg['encoder_sha']==sha(ROOT/'runs'/f'SSL-{path}'/f'encoder-{stage}.pt')
                    _,best=load_best(run,'cpu')
                    assert best['config']==cfg and best['meta']==meta
                rank=grouped(run,d,full)
                m=read(run/'validation.json')
                info=dict(epoch=m['epoch'])
            ranks[tag]=rank
            rare=np.asarray(full['counts'])[y]<100
            hit=(rank[:,:3]==y[:,None]).any(1)
            info.update(mode=mode,path=tag,run=run.name,macro_f1=m['macro_f1'],top1=m['top1'],
                        top3=m['top3'],rare_top3=hit[rare].mean())
            rows.append(info)
        if not ranks:continue
        samples=dict(zip(ranks,bootstrap(y,list(ranks.values()),d.parent.to_numpy())))
        for a,b in [('B','A'),('D','B'),('D-half','B'),('D','D-half'),('F','A'),('D','F'),
                    ('C','B'),('E','D'),('E','C'),('E','B'),('E','D-half'),('C-half','B'),('C','C-half')]:
            if a not in samples or b not in samples:continue
            delta=samples[a]-samples[b]
            info=dict(mode=mode,comparison=f'{a} vs {b}')
            for i,k in enumerate(['macro_f1','top3']):
                info[k]=delta[0,i]
                info[k+'_lo'],info[k+'_hi']=np.quantile(delta[1:,i],[.025,.975])
            paired.append(info)
    df=pd.DataFrame(rows)
    print(df[['mode','path','macro_f1','top1','top3','rare_top3']].round(4).to_string(index=False))
    df.to_csv(OUT/'scores.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'paired.csv',index=False)


if __name__=='__main__':
    main()

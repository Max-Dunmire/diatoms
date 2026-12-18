"""Local examples at a pre-existing exploratory entropy operating point."""
import json
from pathlib import Path
import sys
import zipfile
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from calibration import anomaly
from frozen import source
from phase2 import load_best, predict
from prepare import ARCHIVE, resize, sha


def examples(rows):
    # Select near within-error quartiles, avoiding hand-picked extremes.
    rows = rows.sort_values(['entropy','annotation_id'])
    return rows.iloc[np.rint(np.arange(1,4)*(len(rows)-1)/4).astype(int)]


def run(name):
    out = Path('reports')/name/'confidence'
    info = json.loads((out/'results.json').read_text())
    root = Path('runs')/name
    assert sha(root/'best.pt') == info['weights']
    net, best = load_best(root,'cpu')
    labels = pd.Index(best['meta']['labels'])
    temp = info['temperature']
    d = source()
    val = d.query("grouped=='val'").copy()
    with np.load(out/'known.npz') as f:
        assert np.array_equal(val.annotation_id,f['validation_ids'])
        assert np.array_equal(d.query("grouped=='calibration'").annotation_id,f['calibration_ids'])
        t = np.quantile(anomaly(f['calibration'],temp)['entropy'],.5,method='higher')
        val['entropy'] = anomaly(f['validation'],temp)['entropy']
        ranks = np.argsort(-f['validation'],axis=1,kind='stable')
    y = labels.get_indexer(val.species)
    assert min(y)>=0
    val['hit'] = (ranks[:,:3]==y[:,None]).any(1)
    val['accept'] = val.entropy < t
    val['frequency'] = pd.cut(np.asarray(best['meta']['counts'])[y],
                              [-1,99,299,np.inf],labels=['rare','mid','common'])
    rows = []
    for group,g in val.groupby('frequency',observed=True):
        rows.append(dict(frequency=group,n=len(g),coverage=g.accept.mean(),
                         top3=g.hit.mean(),accepted_top3=g.hit[g.accept].mean(),
                         rejected_hits=(g.hit & ~g.accept).sum()))
    pd.DataFrame(rows).to_csv(out/'coverage_by_frequency.csv',index=False)
    print(rows)
    u = pd.read_csv('manifests/unknown-d100-v1.csv')
    u = u[(u.reserve=='development') & u.parent.isin(val.parent)].copy()
    saved = pd.read_csv(out/'unknown_scores.csv')
    assert np.array_equal(u.annotation_id,saved.annotation_id)
    u['entropy'] = saved.entropy.to_numpy()
    cases = {'Known rejected, top 3 correct':val[~val.accept & val.hit],
             'Known accepted, top 3 wrong':val[val.accept & ~val.hit]}
    for category,g in u.groupby('category'):
        cases['Unknown accepted, '+category.replace('_',' ')] = g[g.entropy<t]
    fields = ['annotation_id','species','parent','path','entropy']
    chosen = pd.concat([examples(g)[fields].assign(case=k,total=len(g)) for k,g in cases.items()])
    with zipfile.ZipFile(ARCHIVE) as archive:
        imgs = [resize(cv2.imdecode(np.frombuffer(archive.read(p),np.uint8),0)) for p in chosen.path]
    z = predict(net,torch.from_numpy(np.stack(imgs))[:,None],best['config'],best['meta']).numpy()
    np.testing.assert_allclose(anomaly(z,temp)['entropy'],chosen.entropy,atol=1e-4)
    for i, col in enumerate(['first','second','third']):
        chosen[col] = labels[np.argsort(-z,axis=1,kind='stable')[:,i]]
    chosen.drop(columns='path').assign(threshold=t).to_csv(out/'review.csv',index=False)
    canvas = Image.new('RGB',(1800,700),'white')
    pen = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('DejaVuSans.ttf',15)
    pen.text((16,10),f'Exploratory only   /   Reject entropy ≥ {t:.3f}   /   Columns show error quartiles',font=font,fill='black')
    for i,(_,r) in enumerate(chosen.iterrows()):
        x,y = 12+600*(i%3),48+162*(i//3)
        if i%3==0:
            pen.text((x,y),f'{r.case}   ({r.total})',font=font,fill='#135f72')
        canvas.paste(Image.fromarray(imgs[i]),(x,y+32))
        lines = f'{r.annotation_id}   H={r.entropy:.3f}\nLabel  {r.species}\n1  {r.first}\n2  {r.second}\n3  {r.third}'
        width = max(pen.textlength(line,font=font) for line in lines.splitlines())
        fitted = font.font_variant(size=min(15,int(15*470/width)))
        pen.multiline_text((x+102,y+28),lines,font=fitted,fill='black',spacing=5)
    canvas.save(out/'review.png')


if __name__=='__main__':
    run(sys.argv[1])

"""Render a local research preview. Never distribute the generated reference images."""
import argparse
import base64
import html
import json
import os
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

from assistant import shortlist,load_best
from frozen import encoder,encode,source,REV,GROUPS,sha
from prepare import ARCHIVE

def b64(gray):
    scaled=cv2.resize(gray,(max(1,round(gray.shape[1]*min(1,720/max(gray.shape)))),
                           max(1,round(gray.shape[0]*min(1,720/max(gray.shape))))),interpolation=cv2.INTER_AREA)
    return 'data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',scaled)[1]).decode()

def index(root):
    meta=json.loads((root/'meta.json').read_text())
    assert meta['groups']==sha(GROUPS) and meta['revision']==REV
    d=source().query("grouped=='train'")
    rows=[]
    for start in range(0,len(d),512):
        with np.load(root/f'train-{start}.npz') as f:
            assert f['key']==root.name and f['split']=='train'
            assert np.array_equal(f['ids'],d.annotation_id.iloc[start:start+512])
            rows.append(f['features'][:,0])
    return d,torch.nn.functional.normalize(torch.from_numpy(np.concatenate(rows)))

def render(run,root,blob,out):
    net,best=load_best(run,'cpu')
    assert best['meta'].get('protocol')=='parent-v1-cal12'
    result=shortlist(net,best,blob)
    im=cv2.imdecode(np.frombuffer(blob,np.uint8),0)
    bank,features=index(root)
    q=torch.from_numpy(encode(encoder('cpu'),[im])[0,0])
    sim=(features@torch.nn.functional.normalize(q,dim=0)).numpy()
    labels=best['meta']['labels']
    cards=[]
    with zipfile.ZipFile(ARCHIVE) as z:
        for i,label in enumerate(result['candidates'],1):
            pos=np.flatnonzero(bank.species.to_numpy()==label)
            a=bank.iloc[pos[sim[pos].argmax()]]
            other=cv2.imdecode(np.frombuffer(z.read(a.path),np.uint8),0)
            cards.append(f'<article><h2>{i} · <i>{html.escape(label)}</i></h2>'
                         f'<img src="{b64(other)}" alt="Training reference">'
                         f'<p>Genus <i>{html.escape(label.split()[0])}</i> · UDE #{a.annotation_id}</p></article>')
    page=f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Diatom shortlist</title><style>
body{{background:#f7f5ee;color:#103c3c;font:17px/1.5 system-ui;margin:4vw auto;padding:0 4vw;max-width:1100px}}
h1{{font:3rem Georgia;margin:.25em 0}} section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(255px,1fr));gap:1.2rem}}
h2{{font-size:1rem}}img{{width:100%;height:220px;object-fit:contain;background:#e5e5e5}}
aside{{background:#ffebc6;border-left:4px solid #b86525;padding:1em}}details{{padding:1em 0;border-top:1px solid #ccc}}
summary{{cursor:pointer;font-weight:bold}}p{{font-size:.9rem}}</style>
<header>UDE D100 · LOCAL RESEARCH PREVIEW</header><h1>Diatom shortlist</h1>
<aside><b>Expert review required</b> · {html.escape(result['warning'])}</aside>
<h2>Query crop</h2><img src="{b64(im)}" alt="Query crop">
<h2>Closest training reference for each predicted species</h2>
<p>The classifier ranks labels. DINOv2 selects one example per label. Images are independently resized.
Names follow the supplied labels. No specimen measurements are inferred.</p>
<section>{''.join(cards[:3])}</section>
<details><summary>Show ranks 4 and 5</summary><section>{''.join(cards[3:])}</section></details>
<details><summary>Supported labels ({len(labels)})</summary><ul>{''.join('<li>'+html.escape(s)+'</li>' for s in labels)}</ul></details>
<p>{html.escape(run.name)} · epoch {best['epoch']} · Keep this file local. It contains the query and UDE references.</p></html>"""
    with out.open('x',encoding='utf8') as f:
        f.write(page)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('image',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    os.environ['HF_HUB_OFFLINE']='1'
    render(a.run,a.cache,a.image.read_bytes(),a.output)

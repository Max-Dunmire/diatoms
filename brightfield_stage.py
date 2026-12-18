"""Curate a limited, source-disjoint transmitted-light comparison using BBBC010."""
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
import csv,hashlib,io,json
import numpy as np
import cv2
from prepare import sha,resize

ROOT=Path('data/microscopy')
OUT=Path('reports/transfer')
def build():
    cv2.setNumThreads(1)
    archive=ROOT/'BBBC010_v2_images.zip'
    truth=ROOT/'instances.zip'
    assert sha(archive)=='77a82c74d12c0707e861d9b324b47e6a74e316aefe25a3501f596c7a80a0b4f4'
    assert sha(truth)=='19b7ceef05d4a21bb3eec9988ee0b61dd0eeb940fb690125f14bb5919ae8ae44'
    fields={}
    skip=[]
    with ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if '/' in name or '_w2_' not in name:continue
            well=name.split('_')[-3]
            raw=z.read(name)
            if b'Tansmitted light' not in raw or b'2x objective' not in raw:
                skip.append(well)
                continue
            x=np.asarray(Image.open(io.BytesIO(raw)))
            assert x.shape==(520,696) and x.dtype==np.uint16 and well not in fields
            lo,hi=np.percentile(x,[1,99])
            assert hi>lo
            fields[well]=np.clip((x.astype(float)-lo)*255/(hi-lo),0,255).round().astype(np.uint8)
    assert len(fields)==99
    def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
    assert len({digest(x) for x in fields.values()})==len(fields)
    train=np.load('data/transfer/unlabeled.npy',mmap_mode='r')
    hashes={digest(x) for x in train}
    crops,rows=[],[]
    with ZipFile(truth) as z:
        for name in sorted(z.namelist()):
            if not name.startswith('BBBC010_v1_foreground_eachworm/') or not name.endswith('.png'):continue
            well,idx=Path(name).name.split('_')[:2]
            if well not in fields:continue
            mask=Image.open(io.BytesIO(z.read(name)))
            assert mask.size==(696,520)
            box=mask.getbbox()
            if not box:continue
            l,t,r,b=box
            margin=max(2,round(.08*max(r-l,b-t)))
            l,t,r,b=max(0,l-margin),max(0,t-margin),min(696,r+margin),min(520,b+margin)
            im=resize(fields[well][t:b,l:r])
            h=digest(im)
            if h in hashes:continue
            hashes.add(h)
            rows.append(dict(well=well,instance=idx,left=l,top=t,right=r,bottom=b,sha256=h))
            crops.append(im)
    with (OUT/'brightfield.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    data=np.stack(crops)
    np.save(ROOT/'brightfield.npy',data)
    result=dict(archive_sha=sha(archive),mask_sha=sha(truth),excluded=skip,fields=len(set(r['well'] for r in rows)),
                crops=len(data),mean=data.mean()/255,std=data.std()/255,
                std_percentiles=np.percentile(data.std((1,2)),[0,10,50,90,100]).tolist(),
                pixel_sha=sha(ROOT/'brightfield.npy'),manifest_sha=sha(OUT/'brightfield.csv'))
    (OUT/'brightfield.json').write_text(json.dumps(result,indent=2))
    print(result)
    sample=data[np.random.default_rng(42).choice(len(data),24,replace=False)]
    cv2.imwrite(str(OUT/'brightfield.png'),sample.reshape(4,6,96,96).transpose(0,2,1,3).reshape(384,576))
if __name__=='__main__':build()

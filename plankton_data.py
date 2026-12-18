"""Build an unlabeled pool only from the external training partitions."""
from pathlib import Path
import gzip,hashlib,json,sys,zipfile,io,struct
import numpy as np
import cv2
from plankton_fetch import ROOT,SHARDS,REV,LIFE_MD5,sha

OUT=Path('reports/plankton')
DATA=ROOT.parent

def compact(image):
    # Same area resizing and mean padding as P5-C.
    h,w=image.shape
    a,b=[max(1,round(k*96/max(h,w))) for k in (h,w)]
    y,x=(96-a)//2,(96-b)//2
    gray=np.full((96,96),round(image.mean()),dtype=np.uint8)
    gray[y:y+a,x:x+b]=cv2.resize(image,(b,a),interpolation=cv2.INTER_AREA)
    return gray


def whoi():
    import pyarrow.parquet as pq
    meta=json.loads((ROOT/'nf.json').read_text())
    assert meta['sha']==REV
    for i in SHARDS:
        source=ROOT/f'whoi{i}.parquet'
        info=next(v for v in meta['siblings'] if v['rfilename']==f'data/train-{i:05d}-of-00013.parquet')
        assert sha(source)==info['lfs']['sha256']
        for b in pq.ParquetFile(source).iter_batches(1024,columns=['image']):
            for image in b['image'].to_pylist():
                yield str(i)+'/'+image['path'],image['bytes']


def life():
    archive=ROOT/'life.zip'
    assert sha(archive,'md5')==LIFE_MD5
    with zipfile.ZipFile(archive) as outer:
        def names(split):
            lines=outer.read('dataset_files_equal/'+split+'.txt').decode('utf8',errors='replace').splitlines()
            return [line.rsplit(' ',1)[0].replace('\\','/').split('/')[-1].lower() for line in lines]
        train=names('train')
        withheld=set(names('val')+names('test'))
        assert len(set(train))==len(train)
        (OUT/'life_split.json').write_text(json.dumps(dict(listed=len(train),withheld=len(withheld),
            overlapping=len(set(train)&withheld)),indent=2))
        with zipfile.ZipFile(io.BytesIO(outer.read('Flowcam_images_training.zip'))) as z:
            needed=set(train)-withheld
            found=set()
            for entry in z.infolist():
                key=entry.filename.rsplit('/',1)[-1].lower()
                if key in needed and key not in found:
                    found.add(key)
                    yield key,z.read(entry)
            print('LifeWatch matched',len(found),'of',len(needed),flush=True)
            (OUT/'unmatched-life.txt').write_text('\n'.join(sorted(needed-found)))


def digest(array):
    return hashlib.sha256(array).digest()


def prepare(which):
    cv2.setNumThreads(1)
    used=set()
    for x in np.load('data/transfer/unlabeled.npy',mmap_mode='r'):
        used.add(digest(x))
    if which=='life':
        with gzip.open(OUT/'whoi.tsv.gz','rt') as f:
            used.update(bytes.fromhex(line.split('\t')[0]) for line in f)
    pool=DATA/(which+'.u8')
    stats=dict(seen=0,undecodable=0,flat=0,duplicate=0,kept=0)
    sizes=[]
    pick=[]
    with pool.with_suffix('.tmp').open('wb') as fp,gzip.open(OUT/(which+'.tsv.gz'),'wt') as manifest:
        for key,buf in (whoi() if which=='whoi' else life()):
            stats['seen']+=1
            image=cv2.imdecode(np.frombuffer(buf,dtype=np.uint8),0) if buf else None
            if image is None:
                stats['undecodable']+=1
                continue
            x=compact(image)
            if x.max()==x.min():
                stats['flat']+=1
                continue
            h=digest(x)
            if h in used:
                stats['duplicate']+=1
                continue
            used.add(h)
            fp.write(x)
            manifest.write(h.hex()+'\t'+key+'\n')
            if stats['kept']%5000==0:pick.append(x)
            sizes.append(image.shape)
            stats['kept']+=1
            if stats['kept']%50000==0:print(which,stats,flush=True)
    assert stats['kept']>10000,stats
    pool.with_suffix('.tmp').replace(pool)
    stats.update(sha256=sha(pool),size=96,median_hw=np.median(sizes,0).tolist())
    (OUT/(which+'-audit.json')).write_text(json.dumps(stats,indent=2))
    ids=np.linspace(0,len(pick)-1,24,dtype=int)
    cv2.imwrite(str(OUT/(which+'-sample.png')),np.vstack([np.hstack([pick[i] for i in row]) for row in ids.reshape(4,6)]))
    print(which,stats,flush=True)

if __name__=='__main__':
    assert sys.argv[1] in ('whoi','life')
    prepare(sys.argv[1])

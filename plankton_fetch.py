"""Get selected WHOI training shards and LifeWatch from their pinned public releases."""
from pathlib import Path
import hashlib,json,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
ROOT=Path('data/plankton/source')
REV='ba1e637e4cb88323ff5a3adb1db24190c2fb8323'
SHARDS=[0,3,6,9,12]
LIFE='Flowcam_images_training_split_metadata.zip'
LIFE_MD5='980e04046866bc4edbc8ffe31aaad1c3'
def sha(p,alg='sha256'):
    with p.open('rb') as f:return hashlib.file_digest(f,alg).hexdigest()

def get(url,dst,checksum,alg='sha256'):
    if not dst.exists():
        tmp=dst.with_suffix(dst.suffix+'.part')
        if not (tmp.exists() and sha(tmp,alg)==checksum):
            subprocess.run(['curl','-fLsS','--retry','3','--connect-timeout','20','--max-time','1450','-C','-',url,'-o',str(tmp)],check=True)
        assert sha(tmp,alg)==checksum,dst
        tmp.replace(dst)
    assert sha(dst,alg)==checksum
    print('Verified',dst,dst.stat().st_size,flush=True)

def whoi(i):
    d=json.loads((ROOT/'nf.json').read_text())
    assert d['sha']==REV
    name=f'data/train-{i:05d}-of-00013.parquet'
    item=next(x for x in d['siblings'] if x['rfilename']==name)
    get(f'https://huggingface.co/datasets/nf-whoi/whoi-plankton/resolve/{REV}/{name}',
        ROOT/f'whoi{i}.parquet',item['lfs']['sha256'])

if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    if not (ROOT/'nf.json').exists():
        subprocess.run(['curl','-fLsS','https://huggingface.co/api/datasets/nf-whoi/whoi-plankton/revision/'+REV+'?blobs=true','-o',str(ROOT/'nf.json')],check=True)
    if sys.argv[1:]!=['whoi']:
        get('https://zenodo.org/records/16679297/files/'+LIFE,ROOT/'life.zip',LIFE_MD5,'md5')
    if sys.argv[1:]!=['life']:
        with ThreadPoolExecutor(4) as pool:list(pool.map(whoi,SHARDS))

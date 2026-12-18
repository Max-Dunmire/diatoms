"""Verify changed files and keep the last complete export before releasing a remote epoch."""
from pathlib import Path
import hashlib,json,tarfile,shutil,time,re,os
from concurrent.futures import ThreadPoolExecutor

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def receive(msg,get):
    start=time.time()
    root=Path('data/transfer/runs')
    root.mkdir(parents=True,exist_ok=True)
    name=msg['run']
    assert re.fullmatch(r'(SSL-[CDEF]|probe-[ABCDEF]-(0|6|12)|T-[ACDEF]-(0|6|12)-d100v1-s42)',name)
    dst=root/name
    temp=root/(name+'.incoming')
    temp.mkdir(exist_ok=True)
    ticket=msg['ticket']
    assert re.fullmatch('[a-f0-9]{64}',ticket)
    def pull(n):
        assert re.fullmatch('dia-'+ticket[:12]+'-[0-9]+.bin',n)
        p=temp/n
        for attempt in range(3):
            if p.exists() and sha(p)==msg['chunks'][n]:break
            if attempt:print('Retrying failed chunk digest',name,n,flush=True)
            try:
                p.write_bytes(get(n))
            except (ValueError,RuntimeError) as exc:
                if attempt==2:raise
                print('Retrying incomplete transfer',name,n,type(exc).__name__,flush=True)
                time.sleep(1)
        assert sha(p)==msg['chunks'][n]
        return p
    archive=temp/'export.tar'
    with ThreadPoolExecutor(5) as pool,archive.open('wb') as out:
        for p in pool.map(pull,msg['chunks']):
            with p.open('rb') as f:shutil.copyfileobj(f,out)
    with tarfile.open(archive) as tar:
        assert all(m.isfile() and Path(m.name).name==m.name for m in tar)
        tar.extractall(temp,filter='data')
    assert sha(temp/'SHA256')==ticket
    inv=json.loads((temp/'SHA256').read_text())
    for f,h in inv.items():
        assert Path(f).name==f
        if not (temp/f).exists():os.link(dst/f,temp/f)
        assert sha(temp/f)==h
    hist=json.loads((temp/'history.json').read_text()) if 'history.json' in inv else []
    if name.startswith('probe'):
        assert set(inv)=={'probe.json','probe.pt','probe.npz'}
    else:
        assert len(hist) in range(1,13) and hist[-1]['epoch']==len(hist) and 'last.pt' in inv
        assert json.loads((temp/'config.json').read_text())['runner']==sha(root.parent/('ssl_microscopy.py' if name.split('-')[1] in ('C','E') else 'ssl_pilot.py'))
        if dst.exists():
            old=json.loads((dst/'history.json').read_text())
            assert hist[:len(old)]==old and len(hist)-len(old) in (0,1)
    size=archive.stat().st_size
    archive.unlink()
    for n in msg['chunks']:(temp/n).unlink()
    backup=root/(name+'.previous')
    if dst.exists():
        if backup.exists():shutil.rmtree(backup)
        dst.rename(backup)
    temp.rename(dst)
    row=dict(utc=time.strftime('%FT%TZ',time.gmtime()),run=name,epoch=len(hist),bytes=size,
             seconds=round(time.time()-start,2),inventory=ticket)
    with open('reports/transfer/exports.jsonl','a') as f:print(json.dumps(row),file=f)
    print(name,len(hist),size,row['seconds'],hist[-1] if hist else '',flush=True)

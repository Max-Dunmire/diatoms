"""Run the paired screen on a single pod, waiting for verified inputs between jobs."""
from pathlib import Path
import hashlib, json, os, subprocess, sys, tarfile, time

RUNS=Path('runs')
JOBS=['res-direct-10','res-direct-100','conv-direct-100','dino-direct-100',
      'res-old-100','conv-old-100','dino-old-100',
      'res-ssl','res-external-10','res-both-10','res-both-100',
      'res-localssl','res-local-10','res-local-100',
      'conv-ssl','conv-both-100','dino-ssl','dino-both-100']


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    for job in JOBS:
        name='W-'+job
        path=RUNS/name
        ready=Path('/tmp')/(name+'.ready')
        if ready.exists():continue
        args=job.split('-')
        needs=['small']
        if args[0]!='res':needs.append('large')
        if args[1]=='old':needs.append('old')
        if args[1].endswith('ssl'):needs.extend(['whoi','life'])
        start=time.time()
        while any(not Path('/tmp/ok-'+n).exists() for n in needs):
            if Path('overnight/STOP').exists():return
            if time.time()-start>1200:raise TimeoutError(needs)
            time.sleep(3)
        if time.time()>float(os.environ['DEADLINE'])-1600:
            print('DEFER',job,flush=True)
            return
        if Path('overnight/STOP').exists():return
        print('BEGIN',job,time.strftime('%T'),flush=True)
        if len(args)==2:
            cmd=['ssl_pool.py',args[0],'local' if args[1]=='localssl' else 'pool']
        else:cmd=['plankton_trial.py',*args]
        subprocess.run([sys.executable,'-u',*cmd],check=True)
        files=sorted([p for p in path.iterdir() if p.suffix in ('.pt','.npz','.json')])
        assert files and ((path/'last.pt').exists() or args[1]=='old')
        if len(args)==3:assert (path/'robust.npz').exists()
        index=path/'SHA256'
        index.write_text(json.dumps({p.name:sha(p) for p in files},indent=2))
        tar=Path('/tmp')/(name+'.tar')
        with tarfile.open(tar,'w') as f:
            for p in files+[index]:f.add(p,arcname=name+'/'+p.name)
        prefix='/tmp/'+name+'.part'
        subprocess.run(['split','-d','-a','3','-b','32M',str(tar),prefix],check=True)
        manifest=dict(sha=sha(tar),count=len(list(Path('/tmp').glob(name+'.part*'))))
        ready.with_suffix('.tmp').write_text(json.dumps(manifest))
        ready.with_suffix('.tmp').replace(ready)
        tar.unlink()
        print('READY',job,time.strftime('%T'),flush=True)
    print('FINISHED',time.strftime('%T'),flush=True)


if __name__=='__main__':main()

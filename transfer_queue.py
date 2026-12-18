"""Single-GPU stages. Remote exports wait for the workspace acknowledgement."""
import hashlib,json,os,time,sys,tarfile,subprocess
from pathlib import Path
from prepare import sha
if all(arg.split('-')[1] in ('C','E') for arg in sys.argv[1:]):
    import ssl_microscopy as pilot
else:
    import ssl_pilot as pilot

wire=Path('..')
stop=Path('overnight/STOP')
stop.parent.mkdir(exist_ok=True)

def checkpoint(folder):
    inv={p.name:sha(p) for p in folder.iterdir() if p.suffix in ('.pt','.json','.npz')}
    pilot.phase2.save(folder/'SHA256',inv)
    ticket=sha(folder/'SHA256')
    sent=folder/'previous'
    prev=json.loads(sent.read_text()) if sent.exists() else {}
    with tarfile.open('export.tar','w') as tar:
        for name,h in inv.items():
            if prev.get(name)!=h:tar.add(folder/name,arcname=name)
        tar.add(folder/'SHA256',arcname='SHA256')
    chunks={}
    with open('export.tar','rb') as f:
        while data:=f.read(24000000):
            p=wire/f'dia-{ticket[:12]}-{len(chunks)}.bin'
            p.write_bytes(data)
            chunks[p.name]=sha(p)
    msg=dict(run=folder.name,ticket=ticket,chunks=chunks)
    pilot.phase2.save(wire/'dia-ready.json',msg)
    ack=wire/'dia-ack.json'
    limit=time.time()+360
    while True:
        if time.time()>limit:raise TimeoutError('waiting for export verification')
        if ack.exists() and ack.read_text().strip()==ticket:break
        time.sleep(.5)
    sent.write_text(json.dumps(inv))
    for name in chunks:(wire/name).unlink()
    print('Exported',folder.name,ticket[:12],flush=True)
    if stop.exists():raise SystemExit(2)

pilot.exported=checkpoint
for arg in sys.argv[1:]:
    if stop.exists():raise SystemExit(2)
    action,path,stage=arg.split('-')
    print('Begin',arg,flush=True)
    pilot.run(action,path,int(stage))
    print('Finished',arg,flush=True)
print('Batch done',flush=True)

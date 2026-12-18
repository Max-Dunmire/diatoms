"""Port a verified epoch-1 copy to Runpod, recording both source versions."""
from pathlib import Path
import torch, json, hashlib
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
base=Path('runs/P3-06-d100v1-s42')
config=json.loads((base/'config.json').read_text())
src=Path('phase2.py')
assert digest(src)==config['code']['phase2.py']
old="""    import google.colab
    assert torch.cuda.get_device_name() in ('Tesla T4','NVIDIA T4')"""
new="""    if not os.environ.get('RUNPOD_POD_ID') or torch.cuda.device_count()!=1:
        raise RuntimeError('Expected a single GPU Runpod Pod')"""
text=src.read_text()
assert text.count(old)==1
src.write_text(text.replace(old,new).replace('All optimization is restricted to Colab T4.', 'Single GPU Runpod continuation.'))
port=json.loads(json.dumps(config))
port['code']['phase2.py']=digest(src)
for name in ['best.pt','last.pt']:
    state=torch.load(base/name,map_location='cpu',weights_only=False)
    assert state['epoch']==1 and state['config']==config
    state['config']=port
    torch.save(state,base/name)
(base/'config.json').write_text(json.dumps(port,indent=2))

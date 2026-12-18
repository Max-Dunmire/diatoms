"""Prepare the isolated pilot runner, leaving the archived controls intact."""
from pathlib import Path
import json
from prepare import sha
from transfer_data import ROOT,OUT

def stage_runner():
    assert not (ROOT/'runs').exists(), 'Keep the exact runner on resume'
    src=Path('data/runpod-p306/phase2.py')
    control=json.loads(Path('data/runpod-p306/runs/P6A-06-10-d100v1-s42/config.json').read_text())
    assert sha(src)==control['code']['phase2.py']
    text=src.read_text().replace("if not os.environ.get('RUNPOD_POD_ID') or",
        "if not (os.environ.get('RUNPOD_POD_ID') or (os.environ.get('COLAB_RELEASE_TAG') and 'T4' in torch.cuda.get_device_name())) or")
    text=text.replace("        print(record,flush=True)", "        print(record,flush=True)\n        export_epoch(folder)")
    assert text.count('export_epoch(folder)')==1
    (ROOT/'phase2.py').write_text(text)
    (ROOT/'ssl_pilot.py').write_bytes(Path('ssl_pilot.py').read_bytes())
    names=['phase2.py','ssl_pilot.py','metrics.py','prepare.py','configs/recipes.json',
           'unlabeled.npy','downstream.npy','downstream.csv.gz','downstream.json']
    inventory={n:sha(ROOT/n) for n in names}
    audit=json.loads((OUT/'inputs.json').read_text())
    for n,k in zip(names[-4:],['unlabeled_sha','downstream_sha','labeled_manifest_sha','metadata_sha']):
        assert inventory[n]==audit[k]
    (OUT/'runner.json').write_text(json.dumps(inventory,indent=2))

if __name__=='__main__':
    stage_runner()

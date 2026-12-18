"""Stage this file under data/p5c after resolution_cache.py. Run there."""
import json
from pathlib import Path
import sys
import architectures
import phase2
from prepare import sha

def main():
    if len(sys.argv) < 4 or sys.argv[1] not in ('train','verify','validate') or sys.argv[2] != '--recipe':
        raise SystemExit('Use train, verify or validate --recipe P5-C-160 or P5-C-224')
    recipe=sys.argv[3]
    size={'P5-C-160':160, 'P5-C-224':224}[recipe]
    c=architectures.configs()['P4-02']
    ctrl=json.loads(Path('control.json').read_text())
    params={**phase2.RECIPES['P2-00'],**c}
    assert params=={k:v for k,v in ctrl.items() if k not in ('code','seed','recipe')}
    assert all(sha(Path(k))==v for k,v in ctrl['code'].items())
    phase2.TABLE=Path('manifests/active.csv.gz')
    phase2.META=Path(f'manifests/active-{size}.json')
    phase2.CACHE=Path(f'data/crops-{size}.npy')
    meta=json.loads(phase2.META.read_text())
    assert meta['size']==size and meta['protocol']=='parent-v1-cal12'
    phase2.RECIPES[recipe]=dict(c,resolution=size,runner_sha=sha(Path(__file__)))
    phase2.model_for=architectures.build
    phase2.main()

if __name__=='__main__':
    main()

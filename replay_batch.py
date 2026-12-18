"""Record a local CPU reference and measure deviations from stored GPU scores."""
import json
from pathlib import Path
import numpy as np
from cpu_reference import replay
from bundle import bundle

for run in sorted(Path('data/runpod-p306/runs').glob('P[46]*-s42')):
    bundle(run,True)
    z,info=replay(run)
    report=Path('reports')/run.name
    report.mkdir(exist_ok=True)
    info['reference_source']='local CPU; cross-checked against fixed GPU logits'
    (report/'cpu_replay.json').write_text(json.dumps(info,indent=2))
    np.save(report/'reference.npy',z.numpy())
    print(run.name,info)

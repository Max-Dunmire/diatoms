"""Calibrate the provisional lower-rate reference on CPU. Never touch the preview."""
from pathlib import Path
import json,sys
import cv2,numpy as np
from cpu_reference import replay
from resolution_cpu import run
from ensemble import cpu_scores
from probe_calibration import cohorts,analyze
from prepare import sha

model=Path('data/baselines/runs/B3-Stable-d100v1-s42')
out=Path('reports')/model.name
if __name__=='__main__':
    cv2.setNumThreads(1)
    if Path('overnight/STOP').exists():sys.exit()
    out.mkdir(exist_ok=True)
    assert json.loads((model/'SHA256').read_text())['best.pt']==sha(model/'best.pt')
    if not (out/'reference.npy').exists():
        scores,info=replay(model)
        assert info['gpu_mismatches']==0 and info['gpu_top3_matches']==16
        np.save(out/'reference.npy',scores.numpy())
        (out/'cpu_replay.json').write_text(json.dumps(info,indent=2))
    run(224,model)
    if not Path('overnight/STOP').exists():
        sets=cohorts()
        analyze(model.name,cpu_scores(model,sets),sets,sha(model/'best.pt'))

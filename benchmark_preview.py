"""Linux CPU benchmark of the exported shortlist only, without reference search."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile
import numpy as np
import pandas as pd
from package_preview import verify
from assistant import load_best, shortlist

WORKER = """
import json, resource, sys, time
from pathlib import Path
from assistant import load_best, shortlist
import torch
net, best = load_best(Path(sys.argv[1]),'cpu')
for arg in sys.stdin:
    if arg.strip()=='stop':
        break
    start = time.perf_counter()
    result = shortlist(net,best,Path(arg.strip()).read_bytes())
    elapsed = time.perf_counter()-start
    print(json.dumps(dict(seconds=elapsed,result=result,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        threads=torch.get_num_threads(),torch=str(torch.__version__))),flush=True)
"""


def benchmark(root):
    verify(root)
    name = json.loads((root/'bundle.json').read_text())['model']
    run = Path('runs')/name
    original = load_best(run,'cpu')
    val = pd.read_csv('manifests/parent-train-v1.csv.gz').query("split=='val'")
    chosen = val.sample(31,random_state=42)
    rows = []
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile('data/ude.zip') as archive:
        files = []
        for item in chosen.itertuples():
            path = Path(tmp)/str(item.annotation_id)
            path.write_bytes(archive.read(item.path))
            files.append(path)
        start = time.perf_counter()
        with subprocess.Popen([sys.executable,'-B','-c',WORKER,str(run)],cwd=root,
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as worker:
            try:
                for path in files:
                    if Path('overnight/STOP').exists():
                        return
                    worker.stdin.write(str(path)+'\n')
                    worker.stdin.flush()
                    record = json.loads(worker.stdout.readline())
                    if not rows:
                        cold = time.perf_counter()-start
                    assert record.pop('result') == shortlist(*original,path.read_bytes())
                    rows.append(dict(annotation_id=path.name,**record))
            finally:
                worker.stdin.close()
        assert worker.returncode==0
    frame = pd.DataFrame(rows)
    out = Path('reports')/name
    frame.to_csv(out/'preview_cpu.csv',index=False)
    warm = 1000*frame.seconds.iloc[1:]
    result = dict(bundle=root.name,verified=len(rows),first_seconds=cold,
                  warm_n=len(warm),median_ms=warm.median(),p95_ms=warm.quantile(.95),
                  peak_mib=frame.rss_kib.max()/1024,threads=rows[0]['threads'])
    (out/'preview_cpu.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    benchmark(Path(sys.argv[1]))

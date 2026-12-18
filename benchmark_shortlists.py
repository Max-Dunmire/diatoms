"""Measure local CPU prediction, five training references and JSON encoding."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile


def worker(folder):
    import resource
    import torch
    from local_review import ReviewModel, classify, display_threshold

    torch.set_num_threads(2)
    model = ReviewModel('data/review-convnext-v1')
    threshold = display_threshold(model)

    def measure(path, mode):
        blob = path.read_bytes()
        start = time.perf_counter()
        reply = classify(model, blob, threshold)
        length = len(json.dumps(reply).encode())
        if mode == 'reopen':
            model.close()
        elapsed = time.perf_counter() - start
        print(json.dumps(dict(id=path.stem, mode=mode, ms=1000*elapsed, size_bytes=length,
                              expanded=reply['expanded'], rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              torch=str(torch.__version__), threads=torch.get_num_threads())), flush=True)

    first, *rest = sorted(folder.glob('*.png'))
    try:
        measure(first, 'first')
        for i, path in enumerate(rest):
            if Path('overnight/STOP').exists():
                return
            # Alternate order and pre-open the cached archive outside its timed region.
            for mode in (['reopen','cached'] if i%2 else ['cached','reopen']):
                if mode == 'reopen':
                    model.close()
                else:
                    model.references([])
                measure(path, mode)
    finally:
        model.close()


def benchmark():
    import pandas as pd
    from prepare import ARCHIVE
    val = pd.read_csv('manifests/parent-train-v1.csv.gz').query("split=='val'")
    chosen = val.sample(31, random_state=42)
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(ARCHIVE) as archive:
            for r in chosen.itertuples():
                (Path(folder)/f'{r.annotation_id}.png').write_bytes(archive.read(r.path))
        start = time.perf_counter()
        with subprocess.Popen([sys.executable, __file__, folder], stdout=subprocess.PIPE, text=True) as proc:
            for line in proc.stdout:
                if not rows:
                    cold = time.perf_counter() - start
                rows.append(json.loads(line))
        if proc.returncode or len(rows) != 61:
            raise RuntimeError('Incomplete CPU benchmark')
    df = pd.DataFrame(rows)
    result = dict(first_seconds=cold, peak_mib=df.rss_kib.max()/1024, threads=rows[0]['threads'],
                  torch=rows[0]['torch'], warm_crops=30)
    for mode in ('cached','reopen'):
        times = df.loc[df['mode']==mode,'ms']
        result[mode] = dict(median_ms=times.median(), p95_ms=times.quantile(.95))
    out = Path('reports/convnext-blend/shortlists')
    df.to_csv(out/'latency.csv', index=False)
    (out/'latency.json').write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == '__main__':
    if len(sys.argv) == 2:
        worker(Path(sys.argv[1]))
    else:
        benchmark()

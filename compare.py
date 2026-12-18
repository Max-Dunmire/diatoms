"""Recompute validation metrics and report only paired results for completed runs."""
import json
from pathlib import Path
import numpy as np
from metrics import metrics

CONTROLS = {'P2-06':'P2-05b','P2-01':'P2-00','P2-02':'P2-00','P2-03':'P2-00','P2-04':'P2-00',
            'P2-05a':'P2-04','P2-05b':'P2-04'}


def results(root):
    meta = json.loads(Path('manifests/d100-v1.json').read_text())
    runs = {}
    for f in sorted(root.glob('P2-*-d100v1-s*/validation.json')):
        d = f.parent
        cfg = json.loads((d/'config.json').read_text())
        with np.load(d/'validation.npz') as data:
            m = metrics(data['truth'],data['logits'],meta['counts'])
            assert len(np.unique(data['specimen']))==13531
        saved = json.loads(f.read_text())
        assert saved['labels']==meta['labels'] and all(saved[k]==v for k,v in m.items())
        history = json.loads((d/'history.json').read_text())
        assert len(history)==cfg['epochs'] and max(r['f1'] for r in history)==m['macro_f1']
        runs[cfg['recipe'],cfg['seed']] = m
    return runs


def report(runs):
    lines = ['| Recipe | Seed | Validation macro F1 | Top 3 | Rare recall | Control | Δ F1 (pp) |',
             '|---|---|---|---|---|---|---|']
    diffs = {}
    for (recipe,seed),m in sorted(runs.items()):
        ref = CONTROLS.get(recipe)
        delta = '—'
        if (ref,seed) in runs:
            diff = 100*(m['macro_f1']-runs[ref,seed]['macro_f1'])
            diffs.setdefault(recipe,{})[seed]=diff
            delta = f'{diff:+.2f}'
        lines.append(f"| {recipe} | {seed} | {m['macro_f1']:.2%} | {m['top3']:.2%} | "
                     f"{m['rare']['recall']:.2%} | {ref or '—'} | {delta} |")
    for key,pairs in diffs.items():
        if {42,43,44} <= pairs.keys():
            vals = [pairs[i] for i in (42,43,44)]
            lines.append(f'\n{key} vs {CONTROLS[key]} paired Δ F1 over seeds 42–44 '
                         f'{np.mean(vals):+.2f} ± {np.std(vals,ddof=1):.2f} pp (sample SD).')
    if all((r,s) in runs for r in ("P2-00","P2-05b","P2-06") for s in (42,43,44)):
        scores = {r:np.array([runs[r,s]["macro_f1"]*100 for s in (42,43,44)]) for r in ("P2-00","P2-05b","P2-06")}
        for r,a in scores.items():
            diff=a-scores["P2-00"]
            lines.append(f"\n{r} validation macro F1 {a.mean():.2f}% ± {a.std(ddof=1):.2f} pp. Paired Δ vs reference {diff.mean():+.2f} ± {diff.std(ddof=1):.2f} pp.")
    return '\n'.join(lines)


if __name__=='__main__':
    runs = results(Path('runs'))
    if not runs:
        raise SystemExit('No completed validation runs')
    print(report(runs))

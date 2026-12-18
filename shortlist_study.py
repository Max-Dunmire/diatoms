"""Development-only shortlist analysis for the selected ConvNeXt + DINOv2 model."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibration import anomaly, probability
from probe_calibration import cohorts

ROOT = Path('reports/convnext-blend')
CONF = ROOT / 'confidence'
OUT = ROOT / 'shortlists'


def load_data():
    cal, val, unknown = [d.copy().reset_index(drop=True) for d in cohorts()]
    cfg = json.loads((ROOT / 'config.json').read_text())
    meta = json.loads(Path('manifests/parent-train-v1.json').read_text())
    info = json.loads((CONF / 'results.json').read_text())
    labels = pd.Index(cfg['labels'])
    temp = info['temperature']
    assert cfg['labels'] == meta['labels'] and cfg['weights'] == info['weights']
    assert temp == cfg['temperatures'][-1]
    cnn = Path(cfg['cnn']).name
    assert all(d.annotation_id.is_unique for d in (cal, val, unknown))
    with np.load(CONF / 'known.npz') as f, np.load(Path('reports')/cnn/'val-cpu.npz') as ref:
        assert np.array_equal(f['validation_ids'], val.annotation_id)
        assert np.array_equal(f['calibration_ids'], cal.annotation_id)
        assert np.array_equal(ref['ids'], val.annotation_id)
        assert ref['weights'] == cfg['weights'][cnn]
        c, z, baseline = f['calibration'], f['validation'], ref['x']
    scores = pd.read_csv(CONF / 'unknown_scores.csv')
    assert np.array_equal(scores.annotation_id, unknown.annotation_id)
    unknown['entropy'] = scores.entropy
    for d, logits in [(cal, c), (val, z)]:
        y = labels.get_indexer(d.species)
        assert y.min() >= 0 and np.isfinite(logits).all()
        order = np.argsort(-logits, axis=1, kind='stable')
        d['rank_true'] = 1 + (order == y[:, None]).argmax(1)
        d['entropy'] = anomaly(logits, temp)['entropy']
        d['frequency'] = pd.cut(np.asarray(meta['counts'])[y], [0,99,299,np.inf],
                                labels=['rare','mid','common'])
        for i in range(5):
            d[f'choice_{i+1}'] = labels[order[:,i]]
        probs = probability(logits, temp)
        d['extra_mass'] = np.take_along_axis(probs, order[:,3:5], axis=1).sum(1)
    ref_order = np.argsort(-baseline, axis=1, kind='stable')
    val['cnn_rank'] = 1 + (ref_order == labels.get_indexer(val.species)[:,None]).argmax(1)
    return cal, val, unknown


def summary(val):
    # Paired resampling of parent names. Fixed calibration and predictions in each draw.
    parents, ids = np.unique(val.parent, return_inverse=True)
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(parents), np.full(len(parents), 1/len(parents)), size=5000)
    rows = []
    for group in ['all','rare','mid','common']:
        keep = np.ones(len(val), bool) if group=='all' else (val.frequency == group).to_numpy()
        n = keep.sum()
        denom = weights @ np.bincount(ids[keep], minlength=len(parents))
        def metric(x):
            values = np.bincount(ids[keep], weights=np.asarray(x)[keep], minlength=len(parents))
            valid = denom > 0
            samples = (weights @ values)[valid] / denom[valid]
            return [values.sum()/n, *np.quantile(samples, [.025,.975])]
        for method, size in {
            'cnn3':3, 'blend3':3, 'blend4':4, 'blend5':5,
            'entropy':3 + 2 * (~val.passes).astype(int),
            'extra_mass':3 + 2 * val.expand.astype(int),
        }.items():
            hits = (val.cnn_rank if method == 'cnn3' else val.rank_true) <= size
            base = val.rank_true <= 3
            rate, lo, hi = metric(hits)
            delta, dlo, dhi = metric(hits.astype(int)-base.astype(int))
            rows.append(dict(group=group, method=method, n=n, parents=len(np.unique(ids[keep])),
                             mean_size=np.broadcast_to(size, (len(val),))[keep].mean(),
                             hits=hits[keep].sum(), gained=(hits & ~base & keep).sum(),
                             lost=(~hits & base & keep).sum(), hit_rate=rate, lo=lo, hi=hi,
                             vs_blend3=delta, delta_lo=dlo, delta_hi=dhi))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/'comparison.csv', index=False)
    # Randomly expand the same number of lists without looking at the image.
    cases = frame[frame.group == 'all'].set_index('method')
    controls = []
    for name in ('entropy', 'extra_mass'):
        fraction = (cases.loc[name, 'mean_size'] - 3) / 2
        controls.append(dict(method=name, expanded_fraction=fraction,
                             expected_random_gain=fraction * cases.loc['blend5','gained'],
                             observed_gain=cases.loc[name,'gained']))
    pd.DataFrame(controls).to_csv(OUT/'random_control.csv', index=False)
    print(frame[['group','method','n','mean_size','hits','gained','lost','hit_rate','delta_lo','delta_hi']].round(4).to_string(index=False))


def screen(cal, val, unknown):
    # Keep the existing entropy screen. Compare expanding for high entropy with
    # expanding when ranks four and five carry substantial combined probability.
    thresholds = {}
    for key in ['entropy','extra_mass']:
        thresholds[key] = float(np.quantile(cal[key], .5, method='higher'))
    for d in (val, unknown):
        d['passes'] = d.entropy < thresholds['entropy']
    val['expand'] = val.extra_mass >= thresholds['extra_mass']
    cfg = json.loads((ROOT/'config.json').read_text())
    thresholds.update(weights=cfg['weights'], temperatures=cfg['temperatures'], labels=cfg['labels'])
    (OUT/'thresholds.json').write_text(json.dumps(thresholds, indent=2))
    rows = []
    for group, d in [('all',val), *val.groupby('frequency',observed=True),
                     *unknown.groupby('category')]:
        row = dict(group=group, n=len(d), parents=d.parent.nunique(), passed=d.passes.sum(),
                   coverage=d.passes.mean())
        if 'rank_true' in d:
            hit = d.rank_true <= 3
            row.update(passed_misses=(~hit & d.passes).sum(), deferred_hits=(hit & ~d.passes).sum(),
                       passed_top3=hit[d.passes].mean(), deferred_top3=hit[~d.passes].mean())
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/'entropy.csv', index=False)
    print(frame.round(4).to_string(index=False))
    species = val.assign(miss=val.rank_true>3, recovered=val.rank_true.between(4,5),
                         cnn_only=(val.cnn_rank<=3)&(val.rank_true>3),
                         blend_only=(val.rank_true<=3)&(val.cnn_rank>3))
    species.groupby(['frequency','species'],observed=True).agg(
        n=('annotation_id','size'),parents=('parent','nunique'),misses=('miss','sum'),
        miss_rate=('miss','mean'),recovered=('recovered','sum'),cnn_only=('cnn_only','sum'),
        blend_only=('blend_only','sum')).sort_values('misses',ascending=False).to_csv(OUT/'species.csv')


def geometry(val):
    # Native crop dimensions, not estimated valve measurements.
    long = val[['width','height']].max(axis=1)
    short = val[['width','height']].min(axis=1)
    d = val.assign(native_long=long, long_side=pd.cut(long, [0,96,224,448,np.inf]),
                   aspect=pd.cut(long/short, [0,2,4,8,np.inf]),
                   hit3=val.rank_true <= 3, hit5=val.rank_true <= 5,
                   adaptive=val.rank_true <= 3 + 2*(~val.passes).astype(int),
                   cnn3=val.cnn_rank <= 3)
    groups = []
    for feature in ['long_side','aspect']:
        for group, part in [('all', d), *d.groupby('frequency', observed=True)]:
            table = part.groupby(feature, observed=True).agg(
                n=('species','size'), species=('species','nunique'), parents=('parent','nunique'),
                top3=('hit3','mean'), top5=('hit5','mean'), adaptive=('adaptive','mean'),
                cnn3=('cnn3','mean'))
            table.index.name = 'interval'
            groups.append(table.reset_index().assign(feature=feature, frequency=group))
    pd.concat(groups).to_csv(OUT/'geometry.csv', index=False)
    misses = d[d.rank_true > 3]
    pairs = misses.groupby(['species','choice_1']).agg(
        misses=('parent','size'), parents=('parent','nunique'), recovered=('hit5','sum'),
        median_long_side=('native_long','median'))
    pairs.sort_values('misses', ascending=False).to_csv(OUT/'miss_pairs.csv')


def main():
    OUT.mkdir(exist_ok=True)
    cal, val, unknown = load_data()
    screen(cal, val, unknown)
    summary(val)
    geometry(val)


if __name__ == '__main__':
    main()

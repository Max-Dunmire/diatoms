"""Create a private, blinded development panel or pair its ratings with the answer key."""
import argparse
import base64
import hashlib
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from prepare import ARCHIVE
from shortlist_study import load_data

DEST = Path('data/blind-review-v1')
LEVELS = ('species', 'genus', 'uncertain', 'unusable')
ISSUES = ('blur', 'overlap', 'debris', 'truncation', 'orientation', 'fine detail', 'other')


def sample():
    cal, val, dev = load_data()
    threshold = np.quantile(cal.entropy, .5, method='higher')
    low = val.entropy < threshold
    rare_loss = (val.frequency == 'rare') & (val.cnn_rank <= 3) & (val.rank_true > 3)
    pools = {
        'rare lost by blend': val[rare_loss],
        'unknown low entropy': dev[dev.entropy < threshold],
        'confident miss': val[low & (val.rank_true > 3) & ~rare_loss],
        'expanded list rescue': val[~low & val.rank_true.between(4,5) & ~rare_loss],
        'miss outside five': val[~low & (val.rank_true > 5) & ~rare_loss],
        'correct first': val[low & (val.rank_true == 1)],
    }
    rng = np.random.default_rng(42)
    chosen, parents, species = [], set(), set()
    for reason, pool in pools.items():
        count = 0
        for i in rng.permutation(len(pool)):
            row = pool.iloc[i]
            if row.parent in parents or row.species in species:
                continue
            parents.add(row.parent)
            species.add(row.species)
            chosen.append(dict(row, reason=reason, pool_size=len(pool)))
            count += 1
            if count == 4:
                break
        if count != 4:
            raise ValueError(f'Insufficient distinct sources for {reason}')
    rows = pd.DataFrame(chosen).iloc[rng.permutation(len(chosen))].reset_index(drop=True)
    rows.insert(0, 'case', [f'D{i+1:02}' for i in range(len(rows))])
    return rows


def build():
    rows = sample()
    panel = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        for row in rows.itertuples():
            image = cv2.imdecode(np.frombuffer(archive.read(row.path), np.uint8), 0)
            if hashlib.sha256(image.tobytes()).hexdigest() != row.pixel_sha256:
                raise ValueError(f'Crop mismatch for {row.case}')
            # Re-encode the original grayscale pixels to remove embedded metadata.
            ok, png = cv2.imencode('.png', image)
            if not ok:
                raise ValueError('PNG encoding failed')
            panel.append(dict(case=row.case, image=base64.b64encode(png).decode()))
    payload = json.dumps(panel)
    version = hashlib.sha256(payload.encode()).hexdigest()[:16]
    html = Path('blind_review.html').read_text().replace('__PANEL__', payload).replace('__VERSION__', version)
    DEST.mkdir(mode=0o700, parents=True, exist_ok=True)
    fields = ['case','annotation_id','parent','species','genus','reason','pool_size','category',
              'frequency','rank_true','cnn_rank','entropy',*[f'choice_{i}' for i in range(1,6)]]
    key = rows[fields].assign(panel=version)
    path = DEST/'private-key.csv'
    if path.exists() and path.read_text() != key.to_csv(index=False):
        raise ValueError('Existing key differs. Use a new version directory.')
    key.to_csv(path, index=False)
    (DEST/'review.html').write_text(html)
    print(version, len(rows), 'cases from', rows.parent.nunique(), 'parents and', rows.species.nunique(), 'species')
    print(rows.groupby('reason').pool_size.first())


def join(path, dest):
    key = pd.read_csv(DEST/'private-key.csv', dtype={'panel':str})
    data = json.loads(path.read_text())
    if not key.panel.eq(data['panel']).all():
        raise ValueError('Wrong panel version')
    records = data['ratings']
    if set(records) != set(key.case):
        raise ValueError('Case IDs differ from the key')
    result = []
    for row in key.astype(object).where(key.notna(), None).to_dict('records'):
        record = records[row['case']]
        level = record['level']
        label = record['label'].strip()
        if level not in LEVELS or (level in ('species','genus') and not label):
            raise ValueError(f"Finish case {row['case']} before unblinding")
        if not set(record['issues']).issubset(ISSUES):
            raise ValueError('Unknown image quality flag')
        target = row[level] if level in ('species','genus') else None
        exact = target.casefold() == label.casefold() if target else None
        result.append(dict(case=row['case'], level=level, suggested=label, exact_name_match=exact,
                           issues=record['issues'], notes=record['notes'], reference=row))
    # Keep suggestions separate. Never modify annotations or interpret synonyms automatically.
    with dest.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--join', nargs=2, type=Path, metavar=('RATINGS', 'OUTPUT'))
    args = parser.parse_args()
    if args.join:
        join(*args.join)
    else:
        build()

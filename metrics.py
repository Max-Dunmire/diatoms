import numpy as np


def metrics(y, scores, counts):
    y, scores, counts = map(np.asarray, (y, scores, counts))
    n = len(counts)
    if scores.shape != (len(y), n) or not np.isfinite(scores).all():
        raise ValueError('Invalid logits')
    rank = np.argsort(-scores, axis=1, kind='stable')
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (y, rank[:, 0]), 1)
    support, predicted, tp = cm.sum(1), cm.sum(0), cm.diagonal()
    if not support.all():
        raise ValueError('Incomplete evaluation split')
    precision = tp / predicted.clip(min=1)
    recall = tp / support
    f1 = 2 * tp / (support + predicted)
    result = {f'top{k}': float((rank[:, :k] == y[:, None]).any(1).mean())
              for k in (1, 3, 5)}
    result.update(macro_f1=float(f1.mean()), balanced_accuracy=float(recall.mean()),
                  precision=precision.tolist(), recall=recall.tolist(),
                  f1=f1.tolist(), support=support.tolist())
    for key, mask in [('rare', counts < 100), ('mid', (counts >= 100) & (counts < 300)),
                      ('common', counts >= 300)]:
        if mask.any():
            result[key] = dict(classes=int(mask.sum()), recall=float(recall[mask].mean()),
                               macro_f1=float(f1[mask].mean()))
    return result

"""Compare cold substitution replay logits against the untouched Metal graph."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from kv_layer_diff import Capture
from kv_residual import require
from kv_value import ROWS, STEPS


def log_probs(logits):
    x = logits.astype('d')-logits.max(axis=1, keepdims=True)
    return x-np.log(np.exp(x).sum(axis=1, keepdims=True))


def compare(base, candidate, labels, *, delay=0):
    require(base.ndim == 2 and base.shape == candidate.shape and len(labels) == len(base)-1
            and np.isfinite(base).all() and np.isfinite(candidate).all(), 'Invalid logits')
    require(type(delay) is int and 0 <= delay < len(base), 'Invalid replacement delay')
    if delay:
        require(base[:delay].tobytes() == candidate[:delay].tobytes(),
                'Native calibration logits changed before replacement')
        base, candidate, labels = base[delay:], candidate[delay:], labels[delay:]
    ref, test = log_probs(base), log_probs(candidate)
    diff = ref-test
    values = (np.exp(ref)*diff).sum(axis=1)
    require(np.isfinite(values).all() and min(values) >= -1e-10, 'Invalid KL')
    return dict(kl_nats=values.tolist(),
                top1_match=(base.argmax(axis=1) == candidate.argmax(axis=1)).tolist(),
                delta_nll_nats=diff[np.arange(len(labels)), labels].tolist())


def score(root, names, arms, *, delay=0):
    results = {}
    require(len(set(names)) == len(names) and len(set(arms)) == len(arms), 'Duplicate prompt or arm')
    for name in names:
        capture = Capture(root/'captures'/name)
        ids = list(map(int, (root/'ids'/f'{name}.ids').read_text().strip().split(',')))[:ROWS]
        require(hashlib.sha256(','.join(map(str, ids)).encode()).hexdigest() == capture.ids, 'Stale IDs')

        def read(arm):
            return np.fromfile(root/'logits'/name/f'{arm}.f32', '<f4').reshape(STEPS, 131072)

        base = read('native')
        require([hashlib.sha256(row).hexdigest() for row in base] == capture.meta['final_logits_sha256'],
                'Native replay diverged from capture')
        # Row t predicts the token at t+1. The final logit row has no known label.
        results[name] = {arm: compare(base, read(arm), ids[ROWS-STEPS+1:], delay=delay) for arm in arms}
    summary = {}
    for arm in arms:
        kl = np.concatenate([r[arm]['kl_nats'] for r in results.values()])
        match = np.concatenate([r[arm]['top1_match'] for r in results.values()])
        nll = np.concatenate([r[arm]['delta_nll_nats'] for r in results.values()])
        summary[arm] = dict(kl_nats=float(kl.mean()), max_kl_nats=float(kl.max()),
                            top1_match=int(match.sum()), steps=len(match), labels=len(nll),
                            delta_nll_nats=float(nll.mean()) if len(nll) else None)
    return dict(summary=summary, results=results, replacement_delay_rows=delay)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--test', nargs='+', required=True)
    ap.add_argument('--arms', nargs='+', required=True)
    ap.add_argument('--delay', type=int, default=0, choices=range(STEPS),
                    help='Require exact calibration logits and exclude those rows from scoring')
    args = ap.parse_args()
    print(json.dumps(score(args.root, args.test, args.arms, delay=args.delay), indent=2, allow_nan=False))

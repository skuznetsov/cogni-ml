"""Compare aligned Dory2 attention caches across all nine logical visits.

Each directed substitution keeps the target queries and hot tail intact.
A within-prompt PCA on delta vectors is an optimistic diagnostic only.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from kv_residual import attention, require
from kv_value import COLD, ROWS, STEPS, checked, ratio

SLOTS = range(9)
TARGETS = range(8)
PHYSICAL = (5, 12, 19, 26, 33, 19, 26, 33, 42)
LOGICAL = (5, 12, 19, 26, 33, 43, 50, 57, 66)
LOOPS = (None, None, 0, 0, 0, 1, 1, 1, None)


class Capture:
    def __init__(self, path):
        self.path = path
        self.meta = m = json.loads((path/'metadata.json').read_text())
        self.ids = m['ids_used_sha256']
        require(m['schema'] == 'dory2-kv-pairs' and m['version'] == 1
                and m['model_kind'] == 'Dory2 Q4_K_M' and m['loops'] == 2
                and m['cache_mode'] == 'per_loop' and m['context_tokens'] == ROWS
                and m['query_steps'] == STEPS and m['captured_vs_ordinary_logits_bitwise_equal'] is True
                and m['kv_shape'] == [ROWS, 2, 8, 128] and m['kv_dtype'] == 'float16'
                and m['query_shape'] == m['output_shape'] == [STEPS, 24, 128]
                and m['query_dtype'] == m['output_dtype'] == 'float32'
                and [(r['slot'], r['logical'], r['physical'], r['loop']) for r in m['attention_mapping']]
                == list(zip(SLOTS, LOGICAL, PHYSICAL, LOOPS)), f'Invalid nine-slot capture in {path}')

    def read(self, slot, kind='kv'):
        name = f'slot{slot}.{kind}'
        data = checked(self.path/name, self.meta['artifacts_sha256'][name])
        if kind == 'kv':
            return np.frombuffer(data, '<f2').reshape(ROWS, 2, 8, 128)
        require(kind in ('q', 'out'), 'Expected suffix queries or outputs')
        return np.frombuffer(data, '<f4').reshape(STEPS, 24, 128)

    def reference(self, slot, kv):
        q = self.read(slot, 'q')
        ref = attention(q, kv)
        energy = float(np.sum(ref**2))
        drift = ratio(float(np.sum((ref-self.read(slot, 'out'))**2)), energy)
        require(drift < 1e-5, f'CPU attention disagrees with slot {slot} in {self.path}')
        return q, ref, energy, drift


def distances(x):
    """x[slot, token, ...]. Rows are targets, columns are donors."""
    flat = x.reshape(len(x), -1).astype('d')
    gram = flat @ flat.T
    norm = gram.diagonal()
    require(np.isfinite(gram).all() and np.all(norm > 0), 'Invalid slot energy')
    sse = np.maximum(0., norm[:, None] + norm[None, :] - 2*gram)
    means = flat.reshape(len(x), len(x[0]), -1).mean(1)
    centered = gram - len(x[0]) * (means @ means.T)
    require(np.all(centered.diagonal() > 0), 'Constant slot')

    def cosine(g):
        return (g / np.sqrt(np.outer(g.diagonal(), g.diagonal()))).tolist()
    return dict(cosine=cosine(gram), centered_cosine=cosine(centered),
                relative_l2=np.sqrt(sse/norm[:, None]).tolist(),
                rms=np.sqrt(norm/flat.shape[1]).tolist())


def concentration(delta):
    """How much centered error could a separate optimal basis per head remove?"""
    x = delta.astype('d').transpose(1, 0, 2)
    energy = (x*x).sum((0, 2))
    x -= x.mean(axis=1, keepdims=True)
    eigen = np.linalg.eigvalsh(x.transpose(0, 2, 1) @ x)[:, ::-1]
    captured = np.cumsum(eigen.sum(axis=0))
    require(captured[-1] > 0, 'Constant difference')
    return dict(rank90=int(np.searchsorted(captured, .90*captured[-1]))+1,
                rank16_fraction=float(captured[15]/captured[-1]),
                top1pct_token_fraction=float(np.sort(energy)[-math.ceil(.01*len(energy)):].sum()/energy.sum()))


def compare(src):
    slots = [src.read(i) for i in SLOTS]
    result = dict(ids=src.ids, cold=COLD, slots={})
    for side, label in enumerate(('K', 'V')):
        x = np.stack([kv[:COLD, side] for kv in slots])
        result[label] = distances(x)
        result[label]['residual'] = {
            f'{donor}->{target}': concentration(x[target].astype('f')-x[donor])
            for donor, target in [(8, t) for t in TARGETS] + [(2, 5), (3, 6), (4, 7)]}
    for target, kv in enumerate(slots):
        q, ref, energy, drift = src.reference(target, kv)
        swaps = {}
        for donor, other in enumerate(slots):
            if donor == target:
                continue
            errors = {}
            for name, side in [('K', 0), ('V', 1), ('KV', slice(None))]:
                candidate = kv.copy()
                candidate[:COLD, side] = other[:COLD, side]
                errors[name] = float(np.sum((attention(q, candidate)-ref)**2))
            swaps[donor] = errors
        result['slots'][target] = dict(energy=energy, drift=drift, swap_sse=swaps)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('captures', nargs='+', type=Path)
    args = parser.parse_args()
    require(len({p.name for p in args.captures}) == len(args.captures), 'Duplicate capture names')
    results = {}
    for path in args.captures:
        results[path.name] = compare(Capture(path))
        print(path.name, 'complete', flush=True)
    with args.output.open('x') as out:
        json.dump(results, out, indent=2, allow_nan=False)

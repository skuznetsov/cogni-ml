"""Preserve a few exact cold positions per head using only earlier queries.

This offline oracle has access to the full original prefill. It tests how
much an explicit exception budget helps before designing a streaming encoder.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from kv_layer_diff import Capture, SLOTS, TARGETS
from kv_projection import p8
from kv_residual import attention, require
from kv_value import COLD, PREFIX, ROWS, checked, ratio

COUNT = 8
STRIDE = COLD // COUNT


def priority(q, keys):
    """Sum squared causal probabilities across three GQA queries per head."""
    n = len(q)
    require(keys.shape == (PREFIX, 8, 128) and 0 < n <= PREFIX-COLD
            and q.shape == (n, 24, 128) and np.isfinite(q).all() and np.isfinite(keys).all(),
            'Invalid calibration window')
    queries = q.reshape(n, 8, 3, 128).transpose(1, 0, 2, 3).reshape(8, -1, 128).astype('d')
    score = (queries @ keys.transpose(1, 2, 0).astype('d')) / math.sqrt(128)
    for i in range(n):
        score[:, 3*i:3*i+3, PREFIX-n+i+1:] = -np.inf
    score -= score.max(axis=-1, keepdims=True)
    np.exp(score, out=score)
    score /= score.sum(axis=-1, keepdims=True)
    return np.square(score[:, :, :COLD]).sum(axis=1)


def correct(kv, approx, q):
    """Keep true peaks and spurious predicted peaks. Tie-break by position."""
    require(approx.shape == (COLD, 2, 8, 128) and kv.shape == (PREFIX, 2, 8, 128),
            'Unexpected past rows')
    full = kv.copy()
    full[:COLD] = approx
    relevance = priority(q, kv[:, 0]) + priority(q, full[:, 0])
    indices = np.argsort(-relevance, axis=1, kind='stable')[:, :COUNT]
    corrected = approx.copy()
    for head, index in enumerate(indices):
        corrected[index, :, head] = kv[index, :, head]
    return corrected, indices


def transfer(root, report, dest):
    """Test whether the prefix effect also holds without learned projections."""
    results = {}
    for group in report['splits'].values():
        for name, ids in group.items():
            src = Capture(root/'captures'/name)
            require(ids == src.ids, 'Invalid transfer prompt')
            rows = {}
            out = dest/'replay'/name/'p8_first1'
            if name in report['splits']['test']:
                out.mkdir(parents=True)
            for slot in SLOTS:
                kv = src.read(slot)
                q, ref, energy, _ = src.reference(slot, kv)
                candidates = {'p8': p8(src, slot)}
                if 2 <= slot <= 7:
                    other = slot+3 if slot < 5 else slot-3
                    candidates['repeat'] = src.read(other)[:COLD]
                errors = {}
                for kind, cold in candidates.items():
                    candidate = kv.copy()
                    candidate[:COLD] = cold
                    for count in (0, 1, 32):
                        candidate[:count] = kv[:count]
                        errors[f'{kind}_{count}'] = float(np.sum((attention(q, candidate)-ref)**2))
                        if kind == 'p8' and count == 1 and name in report['splits']['test']:
                            candidate[:COLD].tofile(out/f'slot{slot}.kv')
                rows[slot] = dict(energy=energy, sse=errors)
            results[name] = rows
            print(name, 'transfer complete', flush=True)
    return results


def run(root, dest):
    report = json.loads((dest/'scores.json').read_text())
    cfg = report['models']['dense_p8']
    n = math.ceil((262144-(ROWS-COLD))/STRIDE)
    extra = 8*8*n*(2*128*2+4)
    results = {}
    for name, ids in report['splits']['test'].items():
        src = Capture(root/'captures'/name)
        m = src.meta
        require(ids == src.ids and m['calibration_start'] + m['calibration_steps'] == PREFIX,
                'Invalid calibration boundary')
        folder = dest/'replay'/name
        outputs = {arm: folder/arm for arm in ('patched', 'first1', 'first32')}
        for directory in outputs.values():
            directory.mkdir()
        rows = {}
        for slot in TARGETS:
            fn = f'slot{slot}.kv'
            approx = np.fromfile(folder/'dense_p8'/fn, '<f2').reshape(COLD, 2, 8, 128)
            key = f'slot{slot}.cal.q'
            data = checked(src.path/key, m['artifacts_sha256'][key])
            q = np.frombuffer(data, '<f4').reshape(m['calibration_steps'], 24, 128)
            kv = src.read(slot)
            patched, indices = correct(kv[:PREFIX], approx, q)
            suffix, ref, energy, _ = src.reference(slot, kv)
            control = approx.copy()
            control[::STRIDE] = kv[:COLD:STRIDE]
            errors = {}
            candidates = dict(dense_p8=approx, uniform=control, patched=patched)
            for arm, span, component in [('first1', slice(1), slice(None)),
                                         ('first32', slice(32), slice(None)),
                                         ('skip_first', slice(1, 33), slice(None)),
                                         ('key0', slice(1), 0), ('value0', slice(1), 1)]:
                cold = approx.copy()
                cold[span, component] = kv[span, component]
                candidates[arm] = cold
            for arm, cold in candidates.items():
                if arm in outputs:
                    cold.tofile(outputs[arm]/fn)
                new = kv.copy()
                new[:COLD] = cold
                errors[arm] = float(np.sum((attention(suffix, new)-ref)**2))
            original = report['results'][name][str(slot)]['sse']['dense_p8']
            require(math.isclose(original, errors['dense_p8'], rel_tol=1e-10), 'Stale projected KV')
            rows[slot] = dict(energy=energy, sse=errors, indices=indices.tolist())
        for directory in outputs.values():
            (directory/'slot8.kv').write_bytes((folder/'dense_p8'/'slot8.kv').read_bytes())
        results[name] = rows
    rows = [v for prompt in results.values() for v in prompt.values()]
    pooled = {arm: ratio(sum(r['sse'][arm] for r in rows), sum(r['energy'] for r in rows))
              for arm in rows[0]['sse']}
    return dict(count=COUNT, extra_bytes_at_256k=extra, bytes_at_256k=cfg['bytes_at_256k']+extra,
                target_relative_l2=pooled, results=results, transfer=transfer(root, report, dest))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('models', type=Path)
    args = ap.parse_args()
    result = run(args.root, args.models)
    print(json.dumps(result['target_relative_l2']))
    (args.models/'patch.json').write_text(json.dumps(result, indent=2, allow_nan=False))

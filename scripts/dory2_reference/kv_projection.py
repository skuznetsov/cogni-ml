"""Fit per-visit LastKV maps on separate prompts and score cold-cache substitutions.

Only training prompts supply target rows to the regression. Validation
attention SSE chooses each penalty before any test is scored. Full-precision
donor and exact-key/value arms are diagnostics outside the storage budget.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from kv_layer_diff import Capture, SLOTS, TARGETS
from kv_projection_fit import prepare, project
from kv_residual import attention, require
from kv_value import COLD, ROWS, checked, digest, ratio


def budget(weight_bytes, record=144, copies=1, anchors=0):
    """Persistent payload at 256 Ki tokens, excluding temporary tile storage."""
    hot = ROWS-COLD
    require(0 <= anchors <= COLD and record in (144, 256) and copies in (1, 9)
            and weight_bytes >= 0, 'Invalid storage parameters')
    return (hot*4096*9 + (262144-hot)*16*record*copies
            + weight_bytes + anchors*4096*(9-copies))


def disjoint(splits):
    ids = [s.ids for group in splits for s in group]
    require(all(splits) and len(ids) == len(set(ids)), 'Empty or overlapping fit/validation/test sets')


def p8_info(src):
    path = src.path.parent.parent/'p8'/src.path.name
    meta = json.loads((path/'metadata.json').read_text())
    widths = [meta['record_bytes'][f'slot{i}.kv'] for i in SLOTS]
    require(all(w in (144, 160) for w in widths) and widths[8] == 144
            and meta['wide_records'] == widths.count(160)*COLD*16
            and meta['ids_used_sha256'] == src.ids and meta['cold'] == COLD
            and all(meta['source_sha256'][f'slot{i}.kv'] == src.meta['artifacts_sha256'][f'slot{i}.kv']
                    for i in SLOTS), 'Stale or incompatible P8 input')
    return path, meta, widths


def p8(src, slot):
    path, meta, _ = p8_info(src)
    name = f'slot{slot}.kv'
    data = checked(path/name, meta['artifacts_sha256'][name])
    return np.frombuffer(data, '<f2').reshape(COLD, 2, 8, 128)


def donor(src, codec):
    return p8(src, 8) if codec == 'p8' else src.read(8)[:COLD]


def predict(x, model):
    with np.errstate(over='raise', invalid='raise'):
        out = project(x, *model).astype('<f2')
    require(out.shape == x.shape and np.isfinite(out).all(), 'Invalid projected KV')
    return out


def replace(kv, cold, anchor=0, side=slice(None)):
    require(cold.shape == kv[:COLD].shape and 0 <= anchor <= COLD, 'Invalid cold shape')
    new = kv.copy()
    new[anchor:COLD, side] = cold[anchor:, side]
    return new


def train(train_set, validation, mode, codec, penalties, dest):
    x = np.concatenate([donor(s, codec) for s in train_set])
    probes = [(s, donor(s, codec)) for s in validation]
    best = {}
    grid = {}
    for penalty in penalties:
        solver = prepare(x, mode, penalty)
        grid[penalty] = []
        for slot in TARGETS:
            y = np.concatenate([s.read(slot)[:COLD] for s in train_set])
            model = solver.fit(y)
            error = 0.
            for s, source in probes:
                kv = s.read(slot)
                q, ref, _, _ = s.reference(slot, kv)
                new = replace(kv, predict(source, model))
                error += float(np.sum((attention(q, new)-ref)**2))
            grid[penalty].append(error)
            if slot not in best or error < best[slot][0]:
                best[slot] = (error, penalty, model)
        print(mode, codec, 'ridge', penalty, 'validation SSE', sum(grid[penalty]), flush=True)
        del solver
    size = 0
    for slot, (_, _, (weight, bias)) in best.items():
        require(weight.dtype == np.float16 and bias.dtype == np.float32, 'Unexpected weight precision')
        size += weight.nbytes + bias.nbytes
        np.savez(dest/f'slot{slot}.npz', weight=weight, bias=bias)
    expected = 8*((2048**2 if mode == 'dense' else 8*256**2)*2 + 2048*4)
    require(size == expected, 'Implicit model payload')
    return dict(mode=mode, codec=codec, weight_bytes=size, validation_sse=grid,
                penalties=[best[i][1] for i in TARGETS],
                bytes_at_256k=budget(size, 144 if codec == 'p8' else 256))


def score(src, models, dest):
    sources = {codec: donor(src, codec) for codec in ('p8', 'fp16')}
    results = {}
    for slot in SLOTS:
        kv = src.read(slot)
        q, ref, energy, drift = src.reference(slot, kv)
        row = dict(energy=energy, drift=drift, sse={}, cold_relative_l2={})
        results[slot] = row

        def measure(name, candidate):
            row['sse'][name] = float(np.sum((attention(q, candidate)-ref)**2))

        def record(name, cold):
            measure(name, replace(kv, cold))
            row['cold_relative_l2'][name] = [
                ratio(float(((cold[:, side].astype('d')-kv[:COLD, side])**2).sum()),
                      float((kv[:COLD, side].astype('d')**2).sum())) for side in range(2)]
            if name in models:
                folder = dest/'replay'/src.path.name/name
                folder.mkdir(parents=True, exist_ok=True)
                cold.tofile(folder/f'slot{slot}.kv')

        record('p8', p8(src, slot))
        record('copy', sources['p8'])
        measure('hot_only', kv[COLD:])
        measure('hot_and_first32', np.concatenate([kv[:32], kv[COLD:]]))
        for name, config in models.items():
            source = sources[config['codec']]
            cold = source
            if slot != 8:
                path = dest/name/f'slot{slot}.npz'
                require(digest(path.read_bytes()) == config['sha256'][path.name], 'Stale projection')
                with np.load(path, allow_pickle=False) as data:
                    cold = predict(source, (data['weight'], data['bias']))
            record(name, cold)
            if name == 'dense_p8':
                measure('dense_K_exact_V', replace(kv, cold, side=0))
                measure('exact_K_dense_V', replace(kv, cold, side=1))
                measure('dense_first32', replace(kv, cold, anchor=32 if slot != 8 else 0))
    return results


def summary(rows, slots):
    entries = [r[i] for r in rows.values() for i in slots]
    total = sum(r['energy'] for r in entries)
    return {name: dict(relative_l2=ratio(sum(r['sse'][name] for r in entries), total),
                       worst=max(ratio(r['sse'][name], r['energy']) for r in entries),
                       at_most_p8=sum(r['sse'][name] <= r['sse']['p8'] for r in entries),
                       count=len(entries)) for name in entries[0]['sse']}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path, help='Root containing captures/ and p8/')
    ap.add_argument('output', type=Path)
    for split in ('train', 'validation', 'test'):
        ap.add_argument('--'+split, nargs='+', required=True)
    ap.add_argument('--ridge', nargs='+', type=float, default=[.001, .1, 1.])
    args = ap.parse_args()
    require(all(np.isfinite(v) and v > 0 for v in args.ridge), 'Expected positive finite penalties')
    splits = {k: [Capture(args.root/'captures'/name) for name in getattr(args, k)]
              for k in ('train', 'validation', 'test')}
    disjoint(list(splits.values()))
    out = args.output
    out.mkdir(parents=True)
    report = dict(splits={k: {s.path.name: s.ids for s in v} for k, v in splits.items()},
                  p8_compact_bytes_at_256k=budget(0, copies=9), models={})
    report['p8_record_bytes'] = {s.path.name: p8_info(s)[2] for group in splits.values() for s in group}
    for mode, codec in [('dense', 'fp16'), ('head', 'p8'), ('dense', 'p8')]:
        name = f'{mode}_{codec}'
        (out/name).mkdir()
        config = train(splits['train'], splits['validation'], mode, codec, args.ridge, out/name)
        config['sha256'] = {p.name: digest(p.read_bytes()) for p in sorted((out/name).glob('*.npz'))}
        report['models'][name] = config
        (out/'fit.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    report['results'] = {}
    for s in splits['test']:
        result = score(s, report['models'], out)
        report['results'][s.path.name] = result
        print(s.path.name, 'test complete', flush=True)
    for name, slots in [('targets', TARGETS), ('all_slots', SLOTS)]:
        report[name] = summary(report['results'], slots)
    print(json.dumps(report['targets'], indent=2))
    (out/'scores.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

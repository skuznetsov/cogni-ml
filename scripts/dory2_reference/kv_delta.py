"""Fit page-budgeted P4 value corrections and export native Metal replay inputs."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from kv_residual import require
from kv_value import Input, checked, correction_map, digest, load_profile, ratio, score

PROFILE = '4,8,2,1,8/4,25,4,1,8/4,40,4,1,8'
CAPPED = '4,8,2,1,8/4,25,4,1,8/4,20,4,1,8'
PAGE = 64
MAX_PATCHES = 8


def patch_gains(a, error, original, p8, p4, modes, ridge):
    """Rank channels by their single-change attention SSE gain plus a local prior.

    The residual includes exact and unpatched delta rows and the P8 K error.
    Simultaneous replacements can interact, so the additive prediction is only
    used to choose patches. Fit and evaluation both rescore the decoded bytes.
    """
    rows, heads = np.nonzero(modes == 1)
    mixed = np.choose(modes[..., None], [p8, p4, original])
    residual = error + a @ (mixed.astype('d') - p8).transpose(1, 0, 2)
    gains = np.empty((len(rows), original.shape[-1]), dtype='d')
    for head in range(len(a)):
        active = heads == head
        r = rows[active]
        w = a[head][:, r].T
        d = p4[r, head].astype('d') - original[r, head]
        norm = np.einsum('ij,ij->i', w, w)[:, None]
        gains[active] = 2*d*(w @ residual[head]) + (ridge-1)*norm*d*d
    ids = np.argsort(-gains, axis=1, kind='stable')[:, :MAX_PATCHES].astype('u1')
    return ids, np.take_along_axis(gains, ids, axis=1)


def page_counts(modes, gains, percent):
    """Maximize additive gains within a fraction of each page's fixed-4 overhead.

    Every record rounds up to 4 bytes and each page rounds up to 16. At most
    eight replacements per P4 vector are considered. Cost-free page padding is
    usable even at 0%. A separate unpatched control never spends that padding.
    """
    require(0 <= percent <= 100 and modes.size and np.all((modes >= 0) & (modes <= 2)),
            'Invalid budget or mode')
    selected = np.flatnonzero(modes == 1)
    require(gains.shape == (len(selected), MAX_PATCHES) and np.isfinite(gains).all(),
            'Invalid gains')
    counts = np.zeros(modes.shape, dtype='u1')
    if not len(selected):
        return counts
    # Compute page limits in 32-bit words. Only the incremental cost varies.
    base = np.add.reduceat(np.array([36, 18, 64])[modes.ravel()], np.arange(0, modes.size, PAGE))
    pages = selected // PAGE
    sizes = np.bincount(pages, minlength=len(base))
    start = (base + 3) // 4
    end = (base + 3*sizes + 3) // 4
    budget = 4*(start + (end-start)*percent//100) - base
    # Dynamic programs run in parallel over pages, padding short pages with
    # zero-gain dummy rows. Strict comparisons prefer fewer patches on ties.
    rank = np.arange(len(selected)) - (np.cumsum(sizes)-sizes)[pages]
    shape = (int(sizes.max()), len(base), int(budget.max())+1)
    reward = np.zeros((*shape[:2], MAX_PATCHES))
    reward[rank, pages] = np.cumsum(gains, axis=1)
    pick = np.zeros(shape, dtype='u1')
    best = np.zeros(shape[1:])
    for i, row in enumerate(reward):
        prev = best.copy()
        for n in range(1, MAX_PATCHES+1):
            cost = (3*n + 3)//4
            offer = prev[:, :-cost] + row[:, n-1, None]
            better = offer > best[:, cost:]
            pick[i, :, cost:][better] = n
            np.maximum(best[:, cost:], offer, out=best[:, cost:])
    ids = np.arange(len(base))
    answer = np.zeros(shape[:2], dtype='u1')
    for i in reversed(range(len(reward))):
        n = pick[i, ids, budget]
        answer[i] = n
        budget -= (3*n + 3)//4
    counts.ravel()[selected] = answer[rank, pages]
    return counts


def fit(data, directory, *, cap_last=False):
    """Freeze the previous mode map and vary only the patch policy."""
    from kv_delta_codec import pack, packed_size, unpack
    from kv_value import calibration

    require(data.targets == [2, 3, 4], 'Expected first-visit targets')
    directory.mkdir(parents=True)
    profile = CAPPED if cap_last else PROFILE
    record = dict(ids=data.ids, targets=data.targets, calibration_steps=data.steps,
                  profile=profile, format='DVV2', layers={})
    for slot, recipe in zip(data.targets, load_profile(profile)):
        a, error, original, raw8, cold, raw4, delta, donor, layer = calibration(data, slot)
        p8, p4 = cold[:, 1], delta[:, 1]
        modes, fixed, fixed_sse = correction_map(a, error, original, p8, p4, recipe)
        mask = modes == 1
        ids, gains = patch_gains(a, error, original, p8, p4, modes, recipe.ridge)
        adaptive = np.zeros((*modes.shape, MAX_PATCHES), dtype='u1')
        adaptive[mask] = ids
        policies = {
            'bare': (adaptive, np.zeros_like(modes)),
            'fixed': (np.pad(fixed, ((0, 0), (0, 0), (0, 4))), mask.astype('u1')*4),
            **{f'adapt{p}': (adaptive, page_counts(modes, gains, p)) for p in (25, 50, 100)},
        }
        for name, (indices, counts) in policies.items():
            payload = pack(raw8[:, 1], raw4[:, 1], original, modes, indices, counts)
            require(len(payload) == packed_size(modes, counts), 'Incorrect DVV2 size')
            actual = unpack(payload, donor)
            expected = np.choose(modes[..., None], [p8, p4, original])
            row, head, j = np.nonzero(np.arange(MAX_PATCHES) < counts[..., None])
            ch = indices[row, head, j]
            expected[row, head, ch] = original[row, head, ch]
            require(expected.tobytes() == actual.tobytes(), 'DVV2 reconstruction mismatch')
            change = actual.astype('d') - p8
            sse = float(np.sum((error + a @ change.transpose(1, 0, 2))**2))
            if name == 'fixed':
                require(math.isclose(sse, fixed_sse, rel_tol=1e-9), 'Fixed control drift')
            (directory/f'slot{slot}.{name}.vpack').write_bytes(payload)
            layer['methods'][name] = dict(sha256=digest(payload), size=len(payload),
                patches=np.bincount(counts[mask], minlength=9).tolist(),
                calibration_ratio=ratio(sse, layer['p8_sse']))
        sizes = {k: v['size'] for k, v in layer['methods'].items()}
        require(all(sizes['bare'] <= sizes[f'adapt{p}'] <= sizes['bare'] +
                    (sizes['fixed']-sizes['bare'])*p//100 for p in (25, 50, 100)),
                'Exceeded patch budget')
        layer['modes'] = np.bincount(modes.ravel(), minlength=3).tolist()
        record['layers'][str(slot)] = layer
    (directory/'fit.json').write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')


def evaluate(data, directory, emit=None):
    """Score sealed payloads. Export the raw streams alongside the CPU oracle."""
    from kv_delta_codec import unpack
    from kv_value_codec import _P4_LUT, _P8_LUT

    record = json.loads((directory/'fit.json').read_text())
    require(data.targets == [2, 3, 4] and record.get('format') == 'DVV2', 'Expected DVV2')
    result = score(data, directory, emit, decoder=unpack)
    if emit is not None:
        for name in result['results']:
            _P8_LUT.tofile(emit/name/'p8.lut')
            _P4_LUT.tofile(emit/name/'p4.lut')
        for slot in data.targets:
            raw8 = data.arm(slot, 'p8')[0]
            donor = data.arm(slot+3, 'p8')[0][:, 1]
            raw8.tofile(emit/'p8'/f'slot{slot}.p8')
            for name, info in record['layers'][str(slot)]['methods'].items():
                stem = emit/name/f'slot{slot}'
                raw8[:, 0].tofile(stem.with_suffix('.keys'))
                donor.tofile(stem.with_suffix('.donor'))
                blob = checked(directory/f'slot{slot}.{name}.vpack', info['sha256'])
                stem.with_suffix('.dvv').write_bytes(blob)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fit', 'score'))
    parser.add_argument('capture', type=Path)
    parser.add_argument('packed', type=Path)
    parser.add_argument('scores', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--emit', type=Path, help='Write native replay inputs during scoring')
    parser.add_argument('--cap-last', action='store_true', help='Fit with 20%% P4 at layer 33 instead of 40%%')
    args = parser.parse_args()
    data = Input(args.capture, args.packed, args.scores)
    if args.action == 'fit':
        require(args.emit is None, 'Fit must not access replay queries')
        fit(data, args.directory, cap_last=args.cap_last)
    else:
        require(not args.cap_last, 'Score uses the saved profile')
        print(json.dumps(evaluate(data, args.directory, args.emit), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

"""Directly addressed adaptive Gaussian P8 for frozen-query Dory2 replay.

One logical block covers 64 consecutive positions for one head and one
side (K or V). The code plane is [head, row, side, channel]. A directory
of absolute byte offsets follows it in [head, block, side] order. Bit 0
selects four exact channels instead of two. Within a block, each position
has two half moments and one or two groups of two indices and two high
bytes. The low byte of each exact value occupies its original code slot.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from kv_residual import attention, require
from kv_value import (COLD, HEADS, HOT_BYTES, PREFIX, ROWS, WIDTH, Input,
                      checked, digest, error_metrics, probabilities)
from kv_value_codec import _P8_LUT

BLOCK = 64
SLOTS = tuple(range(2, 8))


def block_mask(gain, percent):
    """Every upgrade costs 256 bytes. Break equal gains in directory order."""
    require(0 <= percent <= 100 and np.isfinite(gain).all(), 'Invalid block allocation')
    selected = np.argsort(-gain.ravel(), kind='stable')[:gain.size*percent//100]
    mask = np.zeros(gain.size, dtype=bool)
    mask[selected] = True
    return mask.reshape(gain.shape)


def _order(rows):
    require(0 < rows <= 262144 and rows % BLOCK == 0, 'Expected whole AP8 blocks')
    return (np.arange(rows*16).reshape(-1, BLOCK, 2, HEADS)
            .transpose(3, 0, 2, 1).reshape(-1, BLOCK))


def _layout(rows, wide):
    sizes = (8 + 4*wide.ravel().astype('i8'))*BLOCK
    start = rows*16*WIDTH + len(sizes)*4
    ends = start + np.cumsum(sizes)
    return ends-sizes, int(ends[-1])


def _offsets(starts, count):
    return starts[:, None] + np.arange(BLOCK)*(4+2*count)


def encode(values, fits, wide):
    """Serialize one cold slot. Input arrays use canonical [row, side, head] order."""
    rows = len(values)
    order = _order(rows)
    require(values.shape == (rows, 2, HEADS, WIDTH) and values.dtype == np.float16 and
            np.isfinite(values).all() and wide.shape == (HEADS, rows//BLOCK, 2)
            and wide.dtype == bool, 'Invalid AP8 source or map')
    starts, size = _layout(rows, wide)
    payload = np.empty(size, dtype='u1')
    payload[values.size:values.size+4*len(starts)].view('<u4')[:] = starts | wide.ravel()
    codes = np.empty((rows*16, WIDTH), dtype='u1')
    bits = np.ascontiguousarray(values, dtype='<f2').view('<u2').reshape(-1, WIDTH)
    for n in (2, 4):
        mask = wide.ravel() == (n == 4)
        if not mask.any():
            continue
        q, moments, ids = fits[n]
        require(q.shape == codes.shape and q.dtype == np.uint8 and
                moments.shape == (len(q), 2) and moments.dtype == np.float16 and
                ids.shape == (len(q), n) and ids.dtype == np.uint8, 'Invalid AP8 candidates')
        index = order[mask].ravel()
        address = _offsets(starts[mask], n).ravel()
        selected = ids[index]
        params = moments[index]
        require(np.all(selected[:, 1:] > selected[:, :-1]) and np.all(selected < WIDTH)
                and np.isfinite(params).all() and np.all(params[:, 1] >= 0), 'Invalid AP8 metadata')
        records = np.empty((len(index), 4 + 2*n), dtype='u1')
        records[:, :4] = params.astype('<f2', copy=False).view('u1')
        original = bits[index[:, None], selected]
        codes[index] = q[index]
        codes[index[:, None], selected] = original & 255
        pairs = records[:, 4:].reshape(-1, n//2, 4)
        pairs[:, :, :2] = selected.reshape(-1, n//2, 2)
        pairs[:, :, 2:] = (original >> 8).reshape(-1, n//2, 2)
        payload[address[:, None]+np.arange(records.shape[1])] = records
    payload[:values.size].reshape(HEADS, rows, 2, WIDTH)[:] = (
        codes.reshape(rows, 2, HEADS, WIDTH).transpose(2, 0, 1, 3))
    return payload.tobytes()


def decode(blob, rows):
    """Decode solely from the serialized stream, rejecting noncanonical data."""
    order = _order(rows)
    base = rows*16*WIDTH
    require(len(blob) >= base+order.shape[0]*4, 'Truncated AP8 directory')
    directory = np.frombuffer(blob, '<u4', count=len(order), offset=base)
    wide = (directory & 1).astype(bool)
    starts, size = _layout(rows, wide)
    require(len(blob) == size and np.array_equal(directory, starts | wide), 'Invalid AP8 directory')
    raw = np.frombuffer(blob, 'u1')
    q = raw[:base].reshape(HEADS, rows, 2, WIDTH).transpose(1, 2, 0, 3).reshape(-1, WIDTH)
    decoded = np.empty(q.shape, dtype='<f2')
    for n in (2, 4):
        mask = wide == (n == 4)
        if not mask.any():
            continue
        index = order[mask].ravel()
        address = _offsets(starts[mask], n).ravel()
        records = raw[address[:, None]+np.arange(4+2*n)]
        moments = records[:, :4].view('<f2').astype('f4')
        pairs = records[:, 4:].reshape(-1, n//2, 4)
        ids = pairs[:, :, :2].reshape(-1, n)
        high = pairs[:, :, 2:].reshape(-1, n).astype('<u2')
        require(np.isfinite(moments).all() and np.all(moments[:, 1] >= 0) and
                np.all(ids[:, 1:] > ids[:, :-1]) and np.all(ids < WIDTH), 'Invalid AP8 record')
        with np.errstate(over='ignore'):
            decoded[index] = moments[:, :1] + moments[:, 1:] * _P8_LUT[q[index]]
        coords = index[:, None], ids
        decoded.view('<u2')[coords] = (high << 8) | q[coords]
    require(np.isfinite(decoded).all(), 'Nonfinite AP8 value')
    return decoded.reshape(rows, 2, HEADS, WIDTH)


def reconstruct(values, fit):
    """Compute the candidate before byte packing as a separate codec check."""
    q, moments, ids = fit
    mu, sigma = moments.astype('f4').T
    with np.errstate(over='ignore'):
        result = (mu[:, None] + sigma[:, None]*_P8_LUT[q]).astype('<f2')
    rows = np.arange(len(result))[:, None]
    result[rows, ids] = values.reshape(-1, WIDTH)[rows, ids]
    require(np.isfinite(result).all(), 'Nonfinite AP8 candidate')
    return result.reshape(values.shape)


def block_gain(q, kv, two, four):
    """Rank upgrades by the change in diagonal attention error on past queries.

    A V error contributes p*dV. A key error changes the logit by ds and
    contributes p*ds*(V-output) to first order. Squared norms are summed
    over queries and rows. Cross terms are omitted only for allocation.
    """
    rows = len(two)
    require(0 < rows <= len(kv)-len(q) and rows % BLOCK == 0 and
            two.shape == four.shape == kv[:rows].shape, 'Invalid calibration prefix')
    a = probabilities(q, kv[:, 0])
    queries = q.astype('d').reshape(-1, HEADS, 3, WIDTH).transpose(1, 0, 2, 3).reshape(HEADS, -1, WIDTH)
    result = np.empty((HEADS, rows//BLOCK, 2))
    for h in range(HEADS):
        v = kv[:, 1, h].astype('d')
        y = a[h] @ v
        p2 = a[h, :, :rows]**2
        dist = ((v[:rows]**2).sum(1) + (y**2).sum(1)[:, None] - 2*(y @ v[:rows].T))
        original = kv[:rows, :, h].astype('d')
        d2, d4 = (c[:, :, h] - original for c in (two, four))
        ds2 = queries[h] @ d2[:, 0].T
        ds4 = queries[h] @ d4[:, 0].T
        k_gain = (p2 * np.maximum(dist, 0.) * (ds2**2 - ds4**2)).sum(0)/WIDTH
        v_gain = p2.sum(0) * (d2[:, 1]**2 - d4[:, 1]**2).sum(1)
        result[h] = np.stack([k_gain, v_gain], axis=1).reshape(-1, BLOCK, 2).sum(1)
    return result


def _prefix(kv, q):
    return digest(kv[:PREFIX].tobytes() + q.tobytes())


def fit_prefix(data, folder, budgets):
    """Fit once per vector and seal each policy before reading later queries."""
    from kv_ap8_fit import fit

    require(len(set(budgets)) == len(budgets) and budgets and
            all(0 <= b <= 100 for b in budgets), 'Invalid AP8 budgets')
    folder.mkdir(parents=True)
    meta = dict(format='ap8-64-v1', ids=data.ids, calibration_steps=data.steps,
                budgets=budgets, slots={})
    for slot in SLOTS:
        kv = data.captured(slot, 'kv')[:PREFIX]
        q = data.captured(slot, 'cal.q')
        cold = kv[:COLD]
        fits = fit(cold.reshape(-1, WIDTH), counts=(2, 4))
        two, four = [reconstruct(cold, fits[n]) for n in (2, 4)]
        gain = block_gain(q, kv, two, four)
        records = {}
        for percent in budgets:
            wide = block_mask(gain, percent)
            blob = encode(cold, fits, wide)
            actual = decode(blob, COLD)
            mask = wide.transpose(1, 2, 0).repeat(BLOCK, axis=0)[..., None]
            require(actual.tobytes() == np.where(mask, four, two).tobytes(),
                    'AP8 reconstruction drift')
            name = f'ap{percent}'
            (folder/f'slot{slot}.{name}').write_bytes(blob)
            records[name] = dict(sha256=digest(blob), size=len(blob),
                                 upgrades=wide.sum(axis=(0, 1)).tolist())
        meta['slots'][str(slot)] = dict(prefix=_prefix(kv, q), records=records)
    (folder/'fit.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')


def score(data, folder, emit=None):
    """Recompute causal attention from sealed bytes against the frozen FP16 cache."""
    meta = json.loads((folder/'fit.json').read_text())
    require(meta['format'] == 'ap8-64-v1' and meta['ids'] == data.ids and
            meta['calibration_steps'] == data.steps, 'AP8 capture mismatch')
    names = ['p8'] + [f'ap{percent}' for percent in meta['budgets']]
    results = {name: dict(total_bytes=HOT_BYTES, sse=0., energy=0.,
                          vs_p8=[], steps_vs_p8=[]) for name in names}
    if emit:
        for name in names:
            dest = emit/name
            dest.mkdir(parents=True)
            _P8_LUT.tofile(dest/'p8.lut')
    for slot in SLOTS:
        kv = data.captured(slot, 'kv')
        info = meta['slots'][str(slot)]
        require(info['prefix'] == _prefix(kv, data.captured(slot, 'cal.q')), 'Stale AP8 prefix')
        q = data.captured(slot, 'q')
        ref = attention(q, kv)
        energy = float(np.sum(ref**2))
        require(np.linalg.norm(ref-data.captured(slot, 'out')) < 1e-5*math.sqrt(energy),
                'Attention oracle disagrees with capture')
        raw, baseline = data.arm(slot, 'p8')
        candidate = kv.copy()
        for name, result in results.items():
            if name == 'p8':
                payload = raw.tobytes()
                candidate[:COLD] = baseline
            else:
                entry = info['records'][name]
                payload = checked(folder/f'slot{slot}.{name}', entry['sha256'])
                require(len(payload) == entry['size'], 'AP8 length mismatch')
                candidate[:COLD] = decode(payload, COLD)
            errors = ((attention(q, candidate)-ref)**2).sum(axis=(1, 2))
            if name == 'p8':
                base = errors
            layer, steps = error_metrics(errors, base)
            result['vs_p8'].append(layer)
            result['steps_vs_p8'].append(steps)
            result['total_bytes'] += len(payload)
            result['sse'] += float(errors.sum())
            result['energy'] += energy
            if emit:
                stem = emit/name/f'slot{slot}'
                q.tofile(stem.with_suffix('.q'))
                candidate.tofile(stem.with_suffix('.kv'))
                stem.with_suffix('.p8' if name == 'p8' else '.ap8').write_bytes(payload)
    for result in results.values():
        result['relative_l2'] = math.sqrt(result['sse']/result['energy'])
        result['within_budget'] = max(result['vs_p8']) <= 1.
    return dict(ids=data.ids, slots=SLOTS, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fit', 'score'))
    for name in ('capture', 'packed', 'scores', 'directory'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--budgets', type=int, nargs='+', help='Percentage of blocks using four exceptions')
    parser.add_argument('--emit', type=Path, help='Export native replay inputs during scoring')
    args = parser.parse_args()
    data = Input(args.capture, args.packed, args.scores)
    if args.action == 'fit':
        require(args.emit is None, 'Fit must not access replay queries')
        fit_prefix(data, args.directory, args.budgets or [0, 50, 100])
    else:
        require(args.budgets is None, 'Scoring uses sealed budgets')
        print(json.dumps(score(data, args.directory, args.emit), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

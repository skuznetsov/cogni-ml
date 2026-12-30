"""Compare bench_p8_pages runs named <prompt>-<mode> with nine-slot captures."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from kv_layer_diff import Capture, SLOTS
from kv_projection_logits import compare
from kv_residual import attention, require
from kv_value import COLD, PREFIX, ROWS, STEPS, checked, ratio


def read_capture(root, name):
    capture = Capture(root/'captures'/name)
    ids = list(map(int, (root/'ids'/f'{name}.ids').read_text().strip().split(',')))[:ROWS]
    require(len(ids) == ROWS and hashlib.sha256(','.join(map(str, ids)).encode()).hexdigest() == capture.ids,
            'Stale IDs')
    return capture, ids


def page_policy(mode, info):
    match = re.fullmatch(r'(pages|uniform|projected|mass)([0-9]{1,3})', mode)
    if match:
        percent, share = int(match[2]), 0
    else:
        match = re.fullmatch(r'(hybrid|spread|query)([0-9]{1,3})x([0-9]{1,3})', mode)
        require(match and 1 <= int(match[3]) <= 100, 'Invalid page mode')
        percent, share = int(match[2]), int(match[3])
    query_weighted = match[1] == 'query'
    key_ranking = {'projected': 'Raw', 'mass': 'SquaredProbability'}.get(match[1])
    require(percent <= 100 and type(info.get('reconstruction_percent', 0)) is int
            and info.get('reconstruction_percent', 0) == share
            and info.get('key_ranking') == key_ranking
            and info.get('stratified', False) is (match[1] == 'spread')
            and info.get('query_weighted', False) is query_weighted,
            'Inconsistent page policy or query weighting')
    # The original pages0 benchmark still captured queries before skipping selection.
    if query_weighted or key_ranking:
        queries = 8 if percent else 0
    else:
        queries = 8 if 'reconstruction_percent' not in info or (percent and share < 100) else 0
    require(type(info.get('query_rows')) is int and info['query_rows'] == queries,
            'Inconsistent calibration count')
    return percent


def _projected_inputs(q, keys):
    q = np.asarray(q)
    keys = np.asarray(keys)
    require(q.ndim == 3 and q.shape[0] > 0 and q.shape[1:] == (24, 128)
            and keys.ndim == 3 and keys.shape[0] >= 2 and keys.shape[1:] == (8, 128)
            and np.isfinite(q).all() and np.isfinite(keys).all(), 'Invalid projected-K input')
    grouped_q = q.astype(np.float64, copy=False).reshape(q.shape[0], 8, 3, 128)
    grouped_q = grouped_q.transpose(1, 0, 2, 3).reshape(8, -1, 128)
    return grouped_q, keys


def calibration_page_plans(q, keys, base, wide, mandatory, budget):
    """Rank cold K upgrades by projected gain, with and without squared attention.

    Keys end at the last calibration query. The last len(q) positions are
    causal hot rows. Base already contains any mandatory Wide pages.
    """
    grouped, keys = _projected_inputs(q, keys)
    base, wide = np.asarray(base), np.asarray(wide)
    require(base.ndim == 3 and base.shape == wide.shape and base.shape[1:] == (8, 128)
            and len(base) > 0 and len(base) % 32 == 0 and len(base)+len(q) <= len(keys)
            and np.isfinite(base).all() and np.isfinite(wide).all(), 'Invalid calibration candidates')
    require(base.dtype == wide.dtype == keys.dtype
            and base[0].tobytes() == keys[0].tobytes() == wide[0].tobytes(),
            'Changed exact sink')
    pages = len(base)//32
    require(type(budget) is int and len(mandatory) <= budget <= pages
            and all(type(p) is int and 0 <= p < pages for p in mandatory)
            and len(set(mandatory)) == len(mandatory), 'Invalid Wide page budget')

    # Keep the three GQA heads separate through softmax. Hot rows and the
    # sink affect normalization even though neither can contribute a gain.
    original = keys.astype(np.float64, copy=False)
    scores = grouped @ original.transpose(1, 2, 0) / np.sqrt(128.)
    for t in range(len(q)):
        scores[:, 3*t:3*t+3, len(keys)-len(q)+t+1:] = -np.inf
    prob = np.exp(scores-scores.max(axis=2, keepdims=True))
    prob /= prob.sum(axis=2, keepdims=True)

    def squared_error(candidate):
        delta = original[:len(base)]-candidate
        return np.square(grouped @ delta.transpose(1, 2, 0))

    def select(gain):
        totals = gain.reshape(8, -1, pages, 32).sum(axis=(0, 1, 3))
        require(np.isfinite(totals).all(), 'Nonfinite calibration gain')
        eligible = (p for p in range(pages) if p not in mandatory and totals[p] > 0)
        ranked = sorted(eligible, key=lambda p: (-totals[p], p))
        return sorted([*mandatory, *ranked[:budget-len(mandatory)]])

    gain = squared_error(base)-squared_error(wide)
    return select(gain), select(gain*np.square(prob[:, :, :len(base)]))


def _projected_qk_sse(q, keys, other=None):
    """Project keys, or other-minus-keys, with bounded batched matmuls."""
    total = 0.0
    for start in range(1, len(keys), 128):
        stop = start+128
        block = keys[start:stop].astype(np.float64, copy=False)
        if other is not None:
            block = other[start:stop].astype(np.float64, copy=False) - block
        projected = np.matmul(q, block.transpose(1, 2, 0))
        total += float(np.sum(projected*projected, dtype=np.float64))
    return total


def projected_k_reference_sse(q, original_k):
    """Squared QK energy over non-sink cold positions, across all GQA heads."""
    q, original_k = _projected_inputs(q, original_k)
    energy = _projected_qk_sse(q, original_k)
    require(np.isfinite(energy) and energy >= 0, 'Invalid original QK energy')
    return energy


def projected_k_metrics(q, original_k, candidate_k, original_qk_sse=None):
    """Project cold K error onto evaluation Q, excluding exact sink position zero."""
    q, original_k = _projected_inputs(q, original_k)
    candidate_k = np.asarray(candidate_k)
    require(candidate_k.shape == original_k.shape and np.isfinite(candidate_k).all(),
            'Invalid projected-K candidate')
    if original_qk_sse is None:
        original_qk_sse = _projected_qk_sse(q, original_k)
    require(np.isfinite(original_qk_sse) and original_qk_sse >= 0,
            'Invalid original QK energy')

    error = _projected_qk_sse(q, original_k, candidate_k)
    require(np.isfinite(error) and error >= 0, 'Invalid projected-K error')
    if original_qk_sse == 0:
        require(error == 0, 'Nonzero projected-K error with zero original QK energy')
        normalized = 0.0
    else:
        normalized = error/original_qk_sse
    return dict(projected_k_sse=error, original_qk_sse=float(original_qk_sse),
                projected_k_normalized_sse=float(normalized))


def read_logits(folder, info, alternate=None):
    if alternate is None:
        return checked(folder/'logits.f32', info['logits_sha256'])
    hashes = info.get('alternate_logits', {})
    require(alternate != info['ids_sha256'] and alternate in hashes, 'Missing or duplicate alternate suffix')
    return checked(folder/f'{alternate}.f32', hashes[alternate])


def score(root, runs, names, modes, shared_prefix=None):
    require(names and modes and len(names) == len(set(names)) and len(modes) == len(set(modes)),
            'Empty or duplicate prompt or mode')
    results, digests = {}, set()
    if shared_prefix:
        original, primary_ids = read_capture(root, shared_prefix)
    for name in names:
        capture, ids = read_capture(root, name)
        require(capture.ids not in digests, 'Duplicate IDs')
        digests.add(capture.ids)
        source = shared_prefix or name
        if shared_prefix:
            require(ids[:PREFIX] == primary_ids[:PREFIX] and capture.ids != original.ids, 'Wrong shared prefix')
            native = runs/f'{source}-fp16'/f'{capture.ids}.f32'
        else:
            original = capture
            native = root/'logits'/name/'native.f32'
        base = np.fromfile(native, '<f4').reshape(STEPS, 131072)
        require([hashlib.sha256(row).hexdigest() for row in base] == capture.meta['final_logits_sha256'],
                'Native logits do not match capture')
        results[name] = arms = {}
        files, signatures, plans, budgets = {}, set(), {}, {}
        for mode in modes:
            folder = runs/f'{source}-{mode}'
            info = json.loads((folder/'result.json').read_text())
            require(info['mode'] == mode and info['ids_sha256'] == original.ids
                    and (info['cold'], info['prefix']) == (COLD, PREFIX),
                    f'Stale run {folder}')
            signatures.add((info['context'], info['prefill_sha256'], info['first']))
            raw = read_logits(folder, info, capture.ids if shared_prefix else None)
            logits = np.frombuffer(raw, '<f4').reshape(base.shape)
            arm = arms[mode] = compare(base, logits, ids[PREFIX+1:])
            arm.update(bytes=info['kv_bytes'], freeze_seconds=info['freeze_seconds'], slots=[])
            if mode == 'fp16':
                require(logits.tobytes() == base.tobytes(), 'FP16 control diverged from capture')
                continue
            if mode == 'p8':
                primary = read_logits(folder, info) if shared_prefix else raw
                require(primary == (root/'logits'/source/'p8.f32').read_bytes(), 'Unmatched P8 replay')
                folder = root/'p8'/source
                meta = json.loads((folder/'metadata.json').read_text())
                require(meta['ids_used_sha256'] == original.ids and meta['cold'] == COLD, 'Stale P8 input')
                files[mode] = [(folder/f'slot{i}.kv', meta['artifacts_sha256'][f'slot{i}.kv']) for i in SLOTS]
                continue
            budgets[mode] = page_policy(mode, info)
            plan = plans[mode] = info['wide_pages']
            require(len(plan) == len(SLOTS) == len(info['decoded_sha256'])
                    and all(sorted(set(p)) == p and all(type(i) is int and 0 <= i < COLD//32 for i in p) for p in plan),
                    'Invalid plan')
            arm['wide'] = list(map(len, plan))
            wanted = (1024 + 9*((info['context']-COLD)*4096 + 4096 + 4*(COLD//32) + COLD*2304)
                      + sum(arm['wide'])*32*256)
            require(arm['bytes'] == wanted, 'Incorrect KV byte count')
            files[mode] = [(folder/f'slot{i}.kv', info['decoded_sha256'][i]) for i in SLOTS]
        require(len(signatures) == 1, 'Unmatched capacity, prefill or first token')
        for mode, plan in plans.items():
            if 'pages0' in plans:
                budget = (budgets[mode]*(COLD//32)+99)//100
                require(all(set(fixed) <= set(p) and len(p) <= max(budget, len(fixed))
                            for fixed, p in zip(plans['pages0'], plan)), 'Missing mandatory page or exceeded budget')
            if (ranked := f'pages{budgets[mode]}') in arms:
                require(arms[mode]['wide'] == arms[ranked]['wide'], 'Unequal per-slot Wide budget')
        for slot in SLOTS:
            kv = capture.read(slot)
            if shared_prefix:
                require(kv[:PREFIX].tobytes() == original.read(slot)[:PREFIX].tobytes(), 'Changed prefix KV')
            q, ref, energy, _ = capture.reference(slot, kv)
            # Match the selector's per-visit objective. The exact sink
            # cannot change a ranking and is excluded from both energies.
            original_kv = kv[1:COLD].astype('d')
            side_energy = np.sum(original_kv**2, axis=(0, 2, 3))
            original_qk_sse = projected_k_reference_sse(q, kv[:COLD, 0])
            for mode in modes:
                if mode == 'fp16':
                    data = kv[:COLD].tobytes()
                else:
                    data = checked(*files[mode][slot])
                if mode not in ('fp16', 'p8'):
                    require(data[:4096] == kv[0].tobytes(), 'Position zero changed')
                trial = kv.copy()
                trial[:COLD] = np.frombuffer(data, '<f2').reshape(kv[:COLD].shape)
                err = 0. if mode == 'fp16' else float(np.sum((attention(q, trial)-ref)**2))
                side_sse = np.sum((trial[1:COLD]-original_kv)**2, axis=(0, 2, 3))
                normalized = np.divide(side_sse, side_energy, out=np.zeros(2), where=side_energy > 0)
                projected = projected_k_metrics(q, kv[:COLD, 0], trial[:COLD, 0], original_qk_sse)
                arms[mode]['slots'].append(dict(sse=err, energy=energy, relative_l2=ratio(err, energy),
                                                kv_normalized_sse=float(normalized.sum()), **projected))
    summary = {}
    for mode in modes:
        rows = [r[mode] for r in results.values()]
        all_slots = [s for row in rows for s in row['slots']]
        kl = np.concatenate([r['kl_nats'] for r in rows])
        summary[mode] = dict(kl_nats=float(kl.mean()), max_kl_nats=float(kl.max()),
                             top1_match=sum(sum(r['top1_match']) for r in rows), steps=len(kl),
                             labels=sum(len(r['delta_nll_nats']) for r in rows),
                             delta_nll_nats=float(np.mean([r['delta_nll_nats'] for r in rows])),
                             mean_kv_bytes=float(np.mean([r['bytes'] for r in rows])),
                             mean_kv_normalized_sse=float(np.mean([s['kv_normalized_sse'] for s in all_slots]))
                             if all_slots else 0.,
                             mean_projected_k_normalized_sse=float(
                                 np.mean([s['projected_k_normalized_sse'] for s in all_slots]))
                             if all_slots else 0.,
                             relative_l2=ratio(sum(s['sse'] for s in all_slots),
                                               sum(s['energy'] for s in all_slots)) if all_slots else 0.,
                             max_slot_l2=max((s['relative_l2'] for s in all_slots), default=0.))
    return dict(summary=summary, results=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('runs', type=Path)
    parser.add_argument('--test', nargs='+', required=True)
    parser.add_argument('--modes', nargs='+', required=True)
    parser.add_argument('--shared-prefix', help='Read alternate continuations from this benchmark prompt')
    args = parser.parse_args()
    print(json.dumps(score(args.root, args.runs, args.test, args.modes, args.shared_prefix), indent=2, allow_nan=False))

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


def score(root, runs, names, modes):
    require(names and modes and len(names) == len(set(names)) and len(modes) == len(set(modes)),
            'Empty or duplicate prompt or mode')
    results, digests = {}, set()
    for name in names:
        capture = Capture(root/'captures'/name)
        ids = list(map(int, (root/'ids'/f'{name}.ids').read_text().strip().split(',')))[:ROWS]
        require(len(ids) == ROWS and hashlib.sha256(','.join(map(str, ids)).encode()).hexdigest() == capture.ids
                and capture.ids not in digests, 'Stale or duplicate IDs')
        digests.add(capture.ids)
        base = np.fromfile(root/'logits'/name/'native.f32', '<f4').reshape(STEPS, 131072)
        require([hashlib.sha256(row).hexdigest() for row in base] == capture.meta['final_logits_sha256'],
                'Native logits do not match capture')
        results[name] = arms = {}
        files, signatures, plans = {}, set(), {}
        for mode in modes:
            folder = runs/f'{name}-{mode}'
            info = json.loads((folder/'result.json').read_text())
            require(info['mode'] == mode and info['ids_sha256'] == capture.ids
                    and (info['cold'], info['prefix'], info['query_rows']) == (COLD, PREFIX, 8),
                    f'Stale run {folder}')
            signatures.add((info['context'], info['prefill_sha256'], info['first']))
            logits = np.frombuffer(checked(folder/'logits.f32', info['logits_sha256']), '<f4').reshape(base.shape)
            arm = arms[mode] = compare(base, logits, ids[PREFIX+1:])
            arm.update(bytes=info['kv_bytes'], freeze_seconds=info['freeze_seconds'], slots=[])
            if mode == 'fp16':
                require(logits.tobytes() == base.tobytes(), 'FP16 control diverged from capture')
                continue
            if mode == 'p8':
                folder = root/'p8'/name
                meta = json.loads((folder/'metadata.json').read_text())
                require(meta['ids_used_sha256'] == capture.ids and meta['cold'] == COLD, 'Stale P8 input')
                files[mode] = [(folder/f'slot{i}.kv', meta['artifacts_sha256'][f'slot{i}.kv']) for i in SLOTS]
                require(logits.tobytes() == (root/'logits'/name/'p8.f32').read_bytes(), 'Unmatched P8 replay')
                continue
            match = re.fullmatch(r'(pages|uniform)([0-9]{1,3})', mode)
            require(match and int(match[2]) <= 100, 'Invalid page mode')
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
                budget = (int(re.search(r'[0-9]+$', mode)[0])*(COLD//32)+99)//100
                require(all(set(fixed) <= set(p) and len(p) <= max(budget, len(fixed))
                            for fixed, p in zip(plans['pages0'], plan)), 'Missing mandatory page or exceeded budget')
            if mode.startswith('uniform') and (ranked := 'pages'+mode[7:]) in arms:
                require(arms[mode]['wide'] == arms[ranked]['wide'], 'Unequal per-slot Wide budget')
        for slot in SLOTS:
            kv = capture.read(slot)
            q, ref, energy, _ = capture.reference(slot, kv)
            for mode, paths in files.items():
                data = checked(*paths[slot])
                if mode != 'p8':
                    require(data[:4096] == kv[0].tobytes(), 'Position zero changed')
                trial = kv.copy()
                trial[:COLD] = np.frombuffer(data, '<f2').reshape(kv[:COLD].shape)
                err = float(np.sum((attention(q, trial)-ref)**2))
                arms[mode]['slots'].append(dict(sse=err, energy=energy, relative_l2=ratio(err, energy)))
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
    args = parser.parse_args()
    print(json.dumps(score(args.root, args.runs, args.test, args.modes), indent=2, allow_nan=False))

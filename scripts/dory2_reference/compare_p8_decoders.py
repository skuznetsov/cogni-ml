"""Check decoder parity and score held-out P8 logits without a full KV capture."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from kv_projection_logits import compare
from kv_residual import require
from kv_value import STEPS, checked


def load_run(folder, ids):
    info = json.loads((folder / 'result.json').read_text())
    prefix, steps = info['prefix'], info['steps']
    prompt = ids[:prefix + STEPS]
    require(prefix >= 4080 and len(prompt) == prefix + STEPS and
            all(0 <= token < 131072 for token in prompt), f'Invalid evaluation IDs for {folder}')
    digest = hashlib.sha256(','.join(map(str, prompt)).encode()).hexdigest()
    require(digest == info['ids_sha256'], f'Stale evaluation IDs for {folder}')
    require(info['context'] == prefix + max(steps, STEPS) and steps > 0 and
            len(info['greedy']) == steps and info['timings'] and info['final_logits_sha256'],
            f'Missing or incomplete greedy replay for {folder}')
    raw = checked(folder / 'logits.f32', info['logits_sha256'])
    return info, np.frombuffer(raw, '<f4').reshape(STEPS, 131072)


def check_fields(ref, run, keys):
    differences = [k for k in keys if ref[k] != run[k]]
    require(not differences, f'Unmatched decoder results for {differences}')


def score(ids_file, fp16, paged, replays):
    ids = list(map(int, ids_file.read_text().strip().split(',')))
    ref, base = load_run(fp16, ids)
    run, logits = load_run(paged, ids)
    require(ref['mode'] == 'fp16' and len(run['wide_pages']) == 9, 'Expected FP16 and paged runs')
    common = ('ids_sha256', 'prefix', 'context', 'steps', 'prefill_sha256', 'first')
    check_fields(ref, run, common + ('decoder', 'sparse_layers'))
    for folder in replays:
        other, _ = load_run(folder, ids)
        check_fields(run, other, common + (
            'mode', 'cold', 'query_rows', 'kv_bytes', 'wide_pages', 'packed_sha256',
            'decoded_sha256', 'logits_sha256', 'alternate_logits', 'greedy', 'final_logits_sha256'))
    start = run['prefix'] + 1
    metrics = compare(base, logits, ids[start:start + STEPS - 1])
    first_difference = next((i for i, pair in enumerate(zip(ref['greedy'], run['greedy']))
                             if pair[0] != pair[1]), run['steps'])
    return dict(prefix=run['prefix'], mode=run['mode'], steps=run['steps'],
                exact_paged_replays=len(replays), common_successors=first_difference,
                top1_rows=sum(metrics['top1_match']), rows=STEPS,
                mean_kl_nats=float(np.mean(metrics['kl_nats'])),
                fp16_kv_bytes=ref['kv_bytes'], paged_kv_bytes=run['kv_bytes'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ids', type=Path)
    parser.add_argument('fp16', type=Path)
    parser.add_argument('paged', type=Path)
    parser.add_argument('replays', type=Path, nargs='*',
                        help='Additional same-policy runs requiring bitwise parity')
    args = parser.parse_args()
    print(json.dumps(score(args.ids, args.fp16, args.paged, args.replays), allow_nan=False))

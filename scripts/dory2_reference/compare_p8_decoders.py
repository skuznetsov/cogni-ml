"""Check decoder parity and score held-out KV logits without a full KV capture."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import gpu_clock
from k6_pages import (POLICIES, SPAN_POLICIES_WITH_METADATA, SPREAD_POLICIES,
                      TWO_BLOCK_POLICIES, cold_bytes, early_query_span,
                      validate_logit_choice, validate_signed_choice_fields)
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


def rank_decode(info, clocks):
    """Use elapsed time for the whole greedy replay, including host overhead."""
    eligible = []
    previous = 0
    for rep, timing in enumerate(info['timings']):
        start, end = timing['start_ns'], timing['end_ns']
        require(type(start) is int and type(end) is int and previous < start < end,
                f'Invalid decode timing boundaries at rep {rep}')
        previous = end
        tps = info['steps'] * 1e9 / (end - start)
        require(math.isclose(timing['tps'], tps, rel_tol=1e-9),
                f'Inconsistent decode timing at rep {rep}')
        clock = gpu_clock.summarize(clocks, start / 1e6, end / 1e6, include_utilization=True)
        if clock is None:
            continue
        mhz, _, coverage, busy = clock
        if mhz >= 1370 and coverage >= .70 and busy >= 70:
            eligible.append(dict(rep=rep, tps=tps, mhz=mhz, coverage=coverage, busy_pct=min(100., busy)))
    return dict(total=len(info['timings']), eligible=len(eligible),
                best=max(eligible, key=lambda row: row['tps'], default=None))


def paired_timing(ref, run, fp16_clocks, paged_clocks):
    check_fields(ref, run, ('steps', 'warmup_steps'))
    fp16 = rank_decode(ref, fp16_clocks)
    paged = rank_decode(run, paged_clocks)
    delta = None
    if fp16['best'] and paged['best'] and ref['greedy'] == run['greedy']:
        delta = 100 * (paged['best']['tps'] / fp16['best']['tps'] - 1)
    return dict(fp16=fp16, paged=paged, delta_percent=delta)


def check_candidate(info):
    mode = info['mode']
    if mode not in ('k6', 'p8-tail', *POLICIES):
        require(mode != 'fp16' and len(info['wide_pages']) == 9, 'Expected a packed KV candidate')
        require('logit_choice' not in info, 'Unexpected logit choice metadata')
        return
    cold = info['cold']
    require(not info['wide_pages'] and cold == info['prefix'] - 1008 and cold > 0,
            'Invalid native KV boundary or page map')
    hot = 9 * (info['context'] - cold) * 4096
    if mode in POLICIES:
        expected_query_rows = 8 if mode in ('k46-q', 'k46-out', *SPAN_POLICIES_WITH_METADATA) else 0
        require(type(info.get('query_rows')) is int and info['query_rows'] == expected_query_rows,
                f'Invalid query rows for {mode}')
        if mode in SPAN_POLICIES_WITH_METADATA:
            expected_span = info['prefix'] - cold if mode in SPREAD_POLICIES else 8
            require(type(info.get('query_span')) is int and info['query_span'] == expected_span,
                    f'Invalid query span for {mode}')
        if mode in TWO_BLOCK_POLICIES:
            expected_early_span = early_query_span(mode, info['prefix'] - cold)
            require(type(info.get('early_query_rows')) is int and info['early_query_rows'] == 8,
                    f'Invalid early query rows for {mode}')
            require(type(info.get('early_query_span')) is int and info['early_query_span'] == expected_early_span,
                    f'Invalid early query span for {mode}')
        else:
            early_rows, early_span = info.get('early_query_rows', 0), info.get('early_query_span', 0)
            require(type(early_rows) is int and early_rows == 0 and
                    type(early_span) is int and early_span == 0,
                    f'Unexpected early query metadata for {mode}')
        expected = [hot + cold_bytes(mode, cold, info['context'], info.get('page_modes'))]
    elif mode == 'k6':
        expected = [hot + 9 * ((cold + 63) // 64) * 8 * 13824]
    else:
        expected = [hot + 1024 + cold * (i * 2304 + (9 - i) * 2560) for i in range(10)]
    require(info['kv_bytes'] in expected, 'Unexpected native KV allocation')
    if mode == 'k46-logit':
        validate_logit_choice(info.get('logit_choice'))
    else:
        require('logit_choice' not in info, 'Unexpected logit choice metadata')
    if mode == 'k46-signed':
        validate_signed_choice_fields(info.get('signed_choice'), expected_input=info.get('first'),
                                      page_count=len(info['page_modes'][0]))
    else:
        require('signed_choice' not in info, 'Unexpected signed choice metadata')


def dense_gap_errors(base, candidate):
    """Absolute distortion of each signed gap on the same two dense token IDs."""
    rows = np.arange(len(base))
    top = base.argmax(axis=1)
    remaining = base.copy()
    remaining[rows, top] = -np.inf
    runner = remaining.argmax(axis=1)

    def gap(x):
        return x[rows, top].astype(np.float64) - x[rows, runner].astype(np.float64)

    return np.abs(gap(candidate) - gap(base))


def score(ids_file, fp16, paged, replays, clocks=None):
    ids = list(map(int, ids_file.read_text().strip().split(',')))
    ref, base = load_run(fp16, ids)
    run, logits = load_run(paged, ids)
    require(ref['mode'] == 'fp16' and ref['kv_bytes'] == ref['context'] * 9 * 4096,
            'Expected FP16 KV control')
    check_candidate(run)
    if run['mode'] == 'k46-logit':
        validate_logit_choice(run.get('logit_choice'), expected_token=ref.get('first'))
        require(run['logit_choice']['top'] == ref['greedy'][0],
                'Logit choice dense top token differs from frozen dense calibration token')
    if run['mode'] == 'k46-signed':
        choice = run['signed_choice']
        compare_count = min(3, len(ref['greedy']))
        require(choice['top'][:compare_count] == ref['greedy'][:compare_count],
                'Signed choice dense tokens differ from frozen dense continuation before EOS')
    common = ('ids_sha256', 'prefix', 'context', 'steps', 'prefill_sha256', 'first')
    check_fields(ref, run, common + ('decoder', 'sparse_layers'))
    for folder in replays:
        other, _ = load_run(folder, ids)
        if run['mode'] in POLICIES:
            check_fields(run, other, ('page_modes',))
        if run['mode'] in SPAN_POLICIES_WITH_METADATA:
            check_fields(run, other, ('query_span',))
        if run['mode'] in TWO_BLOCK_POLICIES:
            check_fields(run, other, ('early_query_span', 'early_query_rows'))
        if run['mode'] == 'k46-logit':
            check_fields(run, other, ('logit_choice',))
        if run['mode'] == 'k46-signed':
            check_fields(run, other, ('signed_choice',))
        check_fields(run, other, common + (
            'mode', 'cold', 'query_rows', 'kv_bytes', 'wide_pages', 'packed_sha256',
            'decoded_sha256', 'logits_sha256', 'alternate_logits', 'greedy', 'final_logits_sha256'))
    start = run['prefix'] + 1
    if run['mode'] == 'k46-logit':
        # The first logged row is not guaranteed to be disjoint from calibration,
        # so exclude it and its label conservatively from the held-out score.
        metrics = compare(base[1:], logits[1:], ids[start + 1:start + STEPS - 1])
    elif run['mode'] == 'k46-signed':
        # Three signed dense self-greedy decisions are calibration, not holdout.
        metrics = compare(base[3:], logits[3:], ids[start + 3:start + STEPS - 1])
    else:
        metrics = compare(base, logits, ids[start:start + STEPS - 1])
    first_difference = next((i for i, pair in enumerate(zip(ref['greedy'], run['greedy']))
                             if pair[0] != pair[1]), run['steps'])
    result = dict(prefix=run['prefix'], mode=run['mode'], steps=run['steps'],
                  exact_paged_replays=len(replays), common_successors=first_difference,
                  top1_rows=sum(metrics['top1_match']), rows=len(metrics['top1_match']),
                  label_rows=len(metrics['delta_nll_nats']),
                  mean_kl_nats=float(np.mean(metrics['kl_nats'])),
                  fp16_kv_bytes=ref['kv_bytes'], paged_kv_bytes=run['kv_bytes'])
    if run['mode'] in ('k46-out', 'k46-early', 'k46-logit', 'k46-signed'):
        # Match the held-out window across the two seeds and the selector.
        if run['mode'] == 'k46-signed':
            skip = 0
            errors = dense_gap_errors(base[3:], logits[3:])
        else:
            skip = 0 if run['mode'] == 'k46-logit' else 1
            errors = dense_gap_errors(base[1:], logits[1:])
        result['post_calibration'] = dict(
            rows=len(errors), margin_mae=float(errors.mean()),
            mean_kl_nats=float(np.mean(metrics['kl_nats'][skip:])),
            top1_rows=sum(metrics['top1_match'][skip:]))
    if run['mode'] in ('k6', 'p8-tail', *POLICIES):
        result['candidate_kv_bytes'] = result.pop('paged_kv_bytes')
    if clocks is not None:
        result['timing'] = paired_timing(ref, run, *(json.loads(p.read_text()) for p in clocks))
        if run['mode'] in ('k6', 'p8-tail', *POLICIES):
            result['timing']['candidate'] = result['timing'].pop('paged')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ids', type=Path)
    parser.add_argument('fp16', type=Path)
    parser.add_argument('paged', type=Path, metavar='candidate', help='Paged P8, p8-tail, k6 or mixed page result directory')
    parser.add_argument('replays', type=Path, nargs='*',
                        help='Additional same-policy runs requiring bitwise parity')
    parser.add_argument('--clocks', nargs=2, type=Path, metavar=('FP16_JSON', 'PAGED_JSON'),
                        help='Rank whole decode passes using the respective gpu_clock.observe traces')
    args = parser.parse_args()
    print(json.dumps(score(args.ids, args.fp16, args.paged, args.replays, args.clocks), allow_nan=False))

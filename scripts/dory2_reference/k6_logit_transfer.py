"""Compare prompt-only logit selection with audited Q4_K_M fixed-history probes."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from k6_joint_audit import _read_probe, audit, mode_digest
from k6_pages import validate_logit_selection
from p6_quality import index_rows, lines

EARLY, LATE, LOGIT = 'k46-early', 'k46-out', 'k46-logit'


def match(probe, arms):
    """Bind free runs to the causal seeds before borrowing their local errors."""
    case = probe['id']
    if any(row['prompt_sha256'] != probe['prompt_sha256'] for row in arms.values()):
        raise ValueError(f'{case}: different inputs')
    for arm in (EARLY, LATE):
        if mode_digest(arms[arm]['page_modes']) != probe['masks'][arm]:
            raise ValueError(f'{case}: probe and free {arm} page maps differ')
    dense, early, late, selected = (arms[name] for name in ('fp16', EARLY, LATE, LOGIT))
    choice = selected['logit_choice']
    winner = validate_logit_selection(choice, selected['page_modes'], selected['ids'],
                                      early['page_modes'], early['ids'], late['page_modes'], late['ids'])
    steps = probe['held_out']
    if (not steps or probe['held_out_ids'] != dense['ids'][:len(steps)]
            or choice['top'] != dense['ids'][0]):
        raise ValueError(f'{case}: mismatched dense replay or calibration argmax')
    # Stop at the first fork. Later coincidences can compare different histories.
    fork = 'identical'
    histories = dense['ids'], early['ids'], late['ids']
    calibration_fork = False
    for position, (ref, left, right) in enumerate(zip(*histories)):
        if ref == left == right:
            continue
        calibration_fork = position == 0
        if ref not in (left, right):
            fork = 'both_differ'
        else:
            fork = 'selected_matches' if (ref == left) == (winner == EARLY) else 'other_matches'
        break
    else:
        if len(set(map(len, histories))) != 1:
            raise ValueError(f'{case}: truncated common trajectory')
    error = {arm: abs(choice[key] - choice['dense_margin'])
             for arm, key in ((EARLY, 'early_margin'), (LATE, 'late_margin'))}
    # The row predicting the first token has already been used for selection.
    later = {arm: math.fsum(v for step in steps[1:] for v in step[arm]) for arm in (EARLY, LATE)}
    error[LOGIT], later[LOGIT] = error[winner], later[winner]
    return dict(id=case, prompt_sha256=probe['prompt_sha256'], winner=winner, fork=fork, calibration_fork=calibration_fork,
                error=error, later=later, later_decisions=len(steps) - 1)


def summarize(rows):
    if (not rows or len({r['id'] for r in rows}) != len(rows)
            or len({r['prompt_sha256'] for r in rows}) != len(rows)):
        raise ValueError('expected distinct cases and prompts')
    count = sum(r['later_decisions'] for r in rows)
    def totals(key):
        return {arm: math.fsum(r[key][arm] for r in rows) for arm in (EARLY, LATE, LOGIT)}
    return dict(prompts=len(rows), choices=dict(Counter(r['winner'] for r in rows)),
                calibration_mae={a: v / len(rows) for a, v in totals('error').items()},
                first_fork=dict(Counter(r['fork'] for r in rows)),
                calibration_forks=sum(r['calibration_fork'] for r in rows),
                after_calibration_fork=dict(Counter(r['fork'] for r in rows if not r['calibration_fork'])),
                later_decisions=count,
                later_sse=totals('later') if count else None)


def cohort(log, scores, original, current, first_eight):
    audit(log, scores, original, split=True, first_eight=first_eight)
    for name in ('inputs.jsonl', 'fp16.jsonl', 'k46-out.jsonl'):
        if (original / name).read_bytes() != (current / name).read_bytes():
            raise ValueError(f'{current}: changed control {name}')
    samples = lines(current / 'inputs.jsonl')
    runs = {arm: index_rows(samples, lines(current / f'{arm}.jsonl'), arm)
            for arm in ('fp16', EARLY, LATE, LOGIT)}
    return [match(row, {arm: run[row['id']] for arm, run in runs.items()})
            for row in _read_probe(log)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', nargs=4, type=Path, action='append', required=True,
                        metavar=('SPLIT_LOG', 'SPLIT_SCORES', 'SPLIT_DIR', 'FREE_DIR'))
    parser.add_argument('--first-eight', action='store_true')
    args = parser.parse_args()
    data = [row for group in args.cohort for row in cohort(*group, args.first_eight)]
    print(json.dumps(summarize(data), allow_nan=False, indent=2))

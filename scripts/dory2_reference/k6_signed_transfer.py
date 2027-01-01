"""Measure transfer beyond the three fitted decisions on a shared FP16-KV history."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from k6_joint_audit import mode_digest
from k6_pages import validate_signed_choice
from p6_quality import index_rows, lines


def measured(choice):
    mask = choice['winner']
    if not mask:
        return choice['seed']
    if mask.bit_count() == 1:
        return choice['singles'][mask.bit_length() - 1]
    if mask != choice['proposal']:
        raise ValueError('unmeasured multi-swap winner')
    return choice['combined']


def check_trace(trace, ref, early, signed):
    """Bind a new replay to separately generated, audited free runs."""
    case = trace['id']
    if any((r['id'], r['prompt_sha256']) != (case, trace['prompt_sha256']) for r in (ref, early, signed)):
        raise ValueError(f'{case}: prompt mismatch')
    choice = signed['signed_choice']
    top, runner, dense = (trace[k] for k in ('top', 'runner', 'dense'))
    n = len(top)
    fitted = min(n, 3)
    if (not n or top != ref['ids'] or choice != trace['choice']
            or any(trace[k][:fitted] != choice[k][:fitted] for k in ('top', 'runner', 'dense'))):
        raise ValueError(f'{case}: changed dense trajectory or calibration')

    def tokens(values):
        return len(values) == n and all(type(t) is int and 0 <= t < 131072 for t in values)

    def gaps(values):
        return len(values) == n and all(type(x) in (int, float) and math.isfinite(x) for x in values)

    if (not tokens(top) or not tokens(runner) or not gaps(dense)
            or any(a == b or g < 0 for a, b, g in zip(top, runner, dense))):
        raise ValueError(f'{case}: invalid dense pairs')
    for key, free, expected in [('early', early, choice['seed']), ('signed', signed, measured(choice))]:
        arm = trace[key]
        pred, margins = arm['predicted'], arm['gaps']
        if (arm['map_sha256'] != mode_digest(free['page_modes']) or not tokens(pred) or not gaps(margins)
                or margins[:fitted] != expected[:fitted]):
            raise ValueError(f'{case}: mismatched {key} replay')
        # Further matches after a free fork are on different input histories.
        fork = next((i for i, (a, b) in enumerate(zip(top, pred)) if a != b), n)
        if free['ids'][:fork + 1] != pred[:fork + 1]:
            raise ValueError(f'{case}: changed free prediction before or at first fork')
        if any((p == a and g < 0) or (p == b and g > 0) for a, b, p, g in zip(top, runner, pred, margins)):
            raise ValueError(f'{case}: prediction contradicts gap')
    if not choice['winner'] and trace['early'] != trace['signed']:
        raise ValueError(f'{case}: seed-only replay changed')
    return trace


def summarize(traces):
    if not traces or any(len({r[k] for r in traces}) != len(traces) for k in ('id', 'prompt_sha256')):
        raise ValueError('expected distinct replay prompts')
    result = {'prompts': len(traces)}
    for name, span in [('fitted', slice(0, 3)), ('later', slice(3, None))]:
        errors = {'early': [], 'signed': []}
        changes = Counter()
        switches = Counter()
        for t in traces:
            ref = t['dense'][span]
            if not ref:
                continue
            losses = []
            for arm in errors:
                delta = [x - y for x, y in zip(t[arm]['gaps'][span], ref, strict=True)]
                errors[arm].extend(delta)
                losses.append(math.fsum(v * v for v in delta))
            changes['better' if losses[1] < losses[0] else 'worse' if losses[1] > losses[0] else 'equal'] += 1
            for a, b, target in zip(t['early']['predicted'][span], t['signed']['predicted'][span],
                                    t['top'][span], strict=True):
                switches['both_match' if a == target == b else 'gained' if b == target
                         else 'lost' if a == target else 'both_differ'] += 1
        count = len(errors['early'])
        result[name] = dict(decisions=count, prompt_sse=dict(changes), top1_vs_dense=dict(switches),
                            rmse={k: math.sqrt(math.fsum(v * v for v in vs) / count) if count else None
                                  for k, vs in errors.items()})
    return result


def cohort(root):
    prompts = lines(root / 'inputs.jsonl')
    ref, early, late, signed = (index_rows(prompts, lines(root / f'{arm}.jsonl'), arm)
                                for arm in ('fp16', 'k46-early', 'k46-out', 'k46-signed'))
    replay = lines(root / 'signed-replay.jsonl')
    if [r['id'] for r in replay] != [p['id'] for p in prompts]:
        raise ValueError('incomplete or reordered replay')
    for prompt, trace in zip(prompts, replay, strict=True):
        case = prompt['id']
        _, expected = validate_signed_choice(signed[case]['signed_choice'], early[case]['page_modes'],
                                             late[case]['page_modes'], expected_input=prompt['ids'][-1])
        if signed[case]['page_modes'] != expected:
            raise ValueError(f'{case}: replay winner map differs from measured policy')
        check_trace(trace, ref[case], early[case], signed[case])
    return replay


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohorts', type=Path, nargs='+')
    args = parser.parse_args()
    print(json.dumps(summarize([t for root in args.cohorts for t in cohort(root)]), indent=2, allow_nan=False))

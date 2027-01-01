"""Compare disjoint-query gates on audited, distinct FP16-KV replay histories."""

import argparse
import json
import math
from pathlib import Path

from k6_joint_audit import _read_probe, audit, held_out_sums

ARMS = ('all-16', 'k46-out', 'k46-early', 'k46-early-joint', 'k46-split')


def compare(reference, candidate):
    def delta(a, b):
        return 100 * (b - a) / a if a else None

    a, b = math.fsum(reference), math.fsum(candidate)
    pairs = list(zip(reference, candidate, strict=True))
    # Sum each reduced cohort independently to avoid cancellation with a large outlier.
    loo = [delta(math.fsum(reference[:i] + reference[i + 1:]),
                 math.fsum(candidate[:i] + candidate[i + 1:])) for i in range(len(pairs))]
    return dict(delta_percent=delta(a, b),
                better=sum(y < x for x, y in pairs), worse=sum(y > x for x, y in pairs),
                tied=sum(y == x for x, y in pairs),
                leave_one_out_percent=None if None in loo else [min(loo), max(loo)])


def summarize(records, limit=None):
    errors = {key: [] for key in ARMS[1:]}
    cases, prompts = set(), set()
    decisions = 0
    for row in records:
        if row['id'] in cases or row['prompt_sha256'] in prompts:
            raise ValueError('duplicate case or prompt in pooled split cohorts')
        cases.add(row['id'])
        prompts.add(row['prompt_sha256'])
        steps = row['held_out'][:limit]
        decisions += len(steps)
        sums = held_out_sums(dict(row, held_out=steps), len(steps), arms=ARMS)
        for key, total in zip(errors, sums, strict=True):
            errors[key].append(total)
    if not cases:
        raise ValueError('no histories to compare')
    comparisons = {
        'early_vs_late': compare(errors['k46-out'], errors['k46-early']),
        'split_vs_early': compare(errors['k46-early'], errors['k46-split']),
        'split_vs_early_joint': compare(errors['k46-early-joint'], errors['k46-split']),
        'split_vs_late': compare(errors['k46-out'], errors['k46-split']),
    }
    return dict(prompts=len(cases), decisions=decisions,
                sse={key: math.fsum(values) for key, values in errors.items()},
                comparisons=comparisons)


def report(records, *, first_eight=False):
    result = {'first_eight': summarize(records, 8)}
    if not first_eight:
        result['full'] = summarize(records)
        # Hold the prompt set fixed across the two segments. Short answers
        # still count in the full report and in the first-eight comparison.
        longer = [row for row in records if len(row['held_out']) > 8]
        if longer:
            result['paired_first_eight'] = summarize(longer, 8)
            result['paired_after_eight'] = summarize(
                [dict(row, held_out=row['held_out'][8:]) for row in longer])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', action='append', nargs=3, required=True, type=Path,
                        metavar=('DIR', 'PROBE_LOG', 'SCORES'))
    parser.add_argument('--first-eight', action='store_true', help='inputs are capped at eight decisions')
    args = parser.parse_args()
    records = []
    for directory, probe, scores in args.suite:
        audit(probe, scores, directory, split=True, first_eight=args.first_eight)
        records.extend(_read_probe(probe))
    result = report(records, first_eight=args.first_eight)
    print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()

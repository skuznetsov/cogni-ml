"""Independent byte accounting and matched weight × KV comparisons for Dory2."""

import math
from collections import Counter

EARLY_POLICIES = ('k46-early', 'k46-logit')
QUERY_SPAN_POLICIES = ('k46-first', 'k46-spread', 'k46-first-spread')
FIRST_POLICIES = ('k46-first', 'k46-first-spread')
SPREAD_POLICIES = ('k46-spread', 'k46-first-spread')
TIE_POLICIES = ('k46-tie',)
TWO_BLOCK_POLICIES = (*TIE_POLICIES, 'k46-split', *EARLY_POLICIES)
SPAN_POLICIES_WITH_METADATA = (*QUERY_SPAN_POLICIES, *TWO_BLOCK_POLICIES, 'k46-joint')
POLICIES = ('k46', 'k46-control', 'k6-guard', 'k46-q', 'k46-out', *SPAN_POLICIES_WITH_METADATA)
PAGE_ARMS = ('bf16', 'fp16', 'bf16-k6', 'k6', 'bf16-k46', 'bf16-k46-q',
             'k46', 'k46-control', 'k6-guard', 'k46-q')
OUTPUT_ARMS = (*PAGE_ARMS, 'bf16-k46-out', 'k46-out')
SPREAD_ARMS = ('bf16', 'fp16', 'bf16-k46-out', 'k46-out',
               'bf16-k46-first', 'k46-first', 'bf16-k46-spread', 'k46-spread',
               'bf16-k46-first-spread', 'k46-first-spread')
TIE_ARMS = ('bf16', 'fp16', 'bf16-k46-out', 'k46-out', 'bf16-k46-tie', 'k46-tie')
JOINT_ARMS = ('bf16', 'fp16', 'bf16-k46-out', 'k46-out', 'bf16-k46-joint', 'k46-joint')
SPLIT_ARMS = ('bf16', 'fp16', 'bf16-k46-out', 'k46-out', 'bf16-k46-split', 'k46-split')
EARLY_ARMS = ('bf16', 'fp16', 'bf16-k46-out', 'k46-out',
              'bf16-k46-early', 'k46-early', 'bf16-k46-logit', 'k46-logit')


def early_query_span(policy, hot):
    if policy not in TWO_BLOCK_POLICIES or hot < 16:
        raise ValueError('expected two disjoint query blocks')
    return hot - 8 if policy == 'k46-tie' else 8


def validate_logit_choice(choice, expected_token=None):
    """Validate the exact free/timing logit-choice record and its deterministic winner."""
    fields = {'winner', 'token', 'top', 'runner', 'dense_margin', 'early_margin', 'late_margin'}
    if not isinstance(choice, dict) or set(choice) != fields:
        raise ValueError('invalid logit_choice fields')
    if choice['winner'] not in ('k46-early', 'k46-out'):
        raise ValueError('invalid logit_choice winner')
    for name in ('token', 'top', 'runner'):
        value = choice[name]
        if type(value) is not int or not 0 <= value < 131072:
            raise ValueError(f'logit_choice {name} is outside token range')
    if choice['top'] == choice['runner']:
        raise ValueError('logit_choice top and runner must differ')
    if expected_token is not None:
        if type(expected_token) is not int or not 0 <= expected_token < 131072:
            raise ValueError('expected logit_choice prompt token is outside token range')
        if choice['token'] != expected_token:
            raise ValueError('logit_choice token does not match prompt token')
    margins = []
    for name in ('dense_margin', 'early_margin', 'late_margin'):
        value = choice[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f'logit_choice {name} is not numeric')
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f'logit_choice {name} is not finite')
        margins.append(value)
    dense, early, late = margins
    if dense < 0:
        raise ValueError('logit_choice dense margin is negative')
    expected = 'k46-early' if abs(early - dense) < abs(late - dense) else 'k46-out'
    if choice['winner'] != expected:
        raise ValueError('logit_choice winner does not match margin rule')
    return expected


def validate_logit_selection(choice, selected_modes, selected_ids,
                             early_modes, early_ids, out_modes, out_ids):
    """Bind a logit-selected map and generated IDs to the named frozen arm."""
    winner = validate_logit_choice(choice)
    expected_modes, expected_ids = ((early_modes, early_ids) if winner == 'k46-early'
                                    else (out_modes, out_ids))
    values = (selected_modes, selected_ids, expected_modes, expected_ids)
    if any(not isinstance(value, list) for value in values):
        raise ValueError('logit winner arms must contain list maps and generated IDs')
    if selected_modes != expected_modes or selected_ids != expected_ids:
        raise ValueError('logit winner map or generated IDs differ from frozen winner arm')
    return winner


def cold_bytes(policy, cold, context, modes):
    """Check every visit separately, including map entries and unused page tails."""
    if (policy not in POLICIES or not 0 < cold < context <= 262144
            or not isinstance(modes, list) or len(modes) != 9):
        raise ValueError('invalid page policy, capacity or visit count')
    n = (cold + 63) // 64 * 8
    exact = n // 64
    if policy == 'k6-guard':
        six = n - exact
    else:
        per_slot = (3 << 30) // 9 // 16384 * 16384 - 32768
        hot = (context - cold + 3) // 4 * 16384
        room = min(per_slot - hot, (per_slot - 1024 * 4096) * n // 32640) - 9732 * n
        if room < 0:
            raise ValueError('unaffordable dense suffix')
        exact = min(exact, room // 23040)
        six = min(n - exact, (room - exact * 23040) // 4096)
    counts = {4: n - six - exact, 6: six, 16: exact}
    for visit in modes:
        if (not isinstance(visit, list) or len(visit) != n
                or any(type(x) is not int or x not in counts for x in visit)
                or any(visit.count(bits) != count for bits, count in counts.items())):
            raise ValueError('invalid page map or protection quota')
        if policy in FIRST_POLICIES:
            first = visit[:8]
            exact_first = min(exact, 8)
            six_first = min(six, 8 - exact_first)
            if first.count(16) != exact_first or first.count(6) != six_first:
                raise ValueError('invalid first-page priority route')
    return 9 * (4 * n + 9728 * counts[4] + 13824 * six + 32768 * exact)


def page_transitions(bf16, q4):
    """Count aligned head-pages by BF16 routing and Q4_K_M routing."""
    counts = Counter()
    for left, right in zip(bf16, q4, strict=True):
        counts.update(f'{a}->{b}' for a, b in zip(left, right, strict=True))
    return dict(counts)


def validate_tie_transitions(k46_out, k46_tie):
    """Require a tie-only refinement to avoid direct 4-bit/16-bit jumps."""
    transitions = page_transitions(k46_out, k46_tie)
    if transitions.get('4->16', 0) or transitions.get('16->4', 0):
        raise ValueError('k46-tie cannot jump directly between 4-bit and 16-bit pages')
    return transitions


def validate_joint_transitions(seed, joint):
    """Full-head rollback is budget neutral only with the same per-head counts."""
    for before, after in zip(seed, joint, strict=True):
        for head in range(8):
            if Counter(before[head::8]) != Counter(after[head::8]):
                raise ValueError('k46-joint changed a KV head quota')
    return page_transitions(seed, joint)


def interactions(rows, policies=('k6', 'k46')):
    """Paired difference in correctness changes. Never treat BF16 as the answer key."""
    result = {}
    for policy in policies:
        delta = {}
        patterns = Counter()
        for row in rows:
            arms = ('bf16', 'bf16-' + policy, 'fp16', policy)
            a, b, c, d = [row['outputs'][arm]['correct'] for arm in arms]
            patterns[f'{int(a)}{int(b)}{int(c)}{int(d)}'] += 1
            change = (d - c) - (b - a)
            if change:
                delta[row['id']] = change
        result[policy] = dict(arms=arms, correctness_patterns=dict(patterns),
                              interaction_sum=sum(delta.values()), nonzero=delta)
    return result

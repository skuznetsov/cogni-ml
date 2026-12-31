"""Independent byte accounting and matched weight × KV comparisons for Dory2."""

from collections import Counter

POLICIES = ('k46', 'k46-control', 'k6-guard', 'k46-q', 'k46-out')
PAGE_ARMS = ('bf16', 'fp16', 'bf16-k6', 'k6', 'bf16-k46', 'bf16-k46-q',
             'k46', 'k46-control', 'k6-guard', 'k46-q')
OUTPUT_ARMS = (*PAGE_ARMS, 'bf16-k46-out', 'k46-out')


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
    return 9 * (4 * n + 9728 * counts[4] + 13824 * six + 32768 * exact)


def page_transitions(bf16, q4):
    """Count aligned head-pages by BF16 routing and Q4_K_M routing."""
    counts = Counter()
    for left, right in zip(bf16, q4, strict=True):
        counts.update(f'{a}->{b}' for a, b in zip(left, right, strict=True))
    return dict(counts)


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

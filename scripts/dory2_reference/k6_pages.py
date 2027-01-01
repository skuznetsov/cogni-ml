"""Independent byte accounting and matched weight × KV comparisons for Dory2."""

import math
from collections import Counter, defaultdict

EARLY_POLICIES = ('k46-early', 'k46-logit', 'k46-signed')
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
SIGNED_ARMS = ('bf16', 'fp16', 'bf16-k46-out', 'k46-out',
               'bf16-k46-early', 'k46-early', 'bf16-k46-signed', 'k46-signed')
SIGNED_CHOICE_FIELDS = frozenset(('inputs', 'top', 'runner', 'dense', 'seed', 'singles',
                                  'combined', 'swaps', 'proposal', 'winner'))
SIGNED_PROTECTED_PAGES = 8
SIGNED_VISIT_ORDER = (0, 8, 1, 7, 2, 6, 3, 5, 4)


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


def signed_swap_recipe(early_modes, out_modes):
    """Return the deterministic, visit-balanced reciprocal-swap recipe.

    The first temporal page (eight head entries) is protected in every visit.
    Within a visit, reciprocal transitions are paired by rank after sorting page
    indexes; visits are then sampled one per pass in inward-out order, up to four
    swaps total.
    """
    if (not isinstance(early_modes, list) or not isinstance(out_modes, list)
            or len(early_modes) != 9 or len(out_modes) != 9):
        raise ValueError('signed maps must contain nine visits')
    page_count = None
    candidates = {}
    for visit, (early, late) in enumerate(zip(early_modes, out_modes, strict=True)):
        if (not isinstance(early, list) or not isinstance(late, list)
                or len(early) != len(late) or not early
                or any(type(mode) is not int or mode not in (4, 6, 16)
                       for mode in (*early, *late))):
            raise ValueError('invalid signed page maps')
        if page_count is None:
            page_count = len(early)
        elif len(early) != page_count:
            raise ValueError('signed maps have inconsistent visit lengths')
        if Counter(early) != Counter(late):
            raise ValueError('signed maps changed a visit histogram')
        groups = defaultdict(list)
        for page in range(SIGNED_PROTECTED_PAGES, len(early)):
            before, after = early[page], late[page]
            if before != after:
                groups[(before, after)].append(page)
        pairs = []
        seen = set()
        for before, after in sorted(groups):
            transition = (before, after)
            reverse = (after, before)
            if transition in seen or reverse not in groups:
                continue
            seen.update((transition, reverse))
            left_pages, right_pages = groups[transition], groups[reverse]
            for left, right in zip(left_pages, right_pages):
                pairs.append((min(left, right), max(left, right)))
        candidates[visit] = sorted(pairs)

    if page_count is None or page_count <= SIGNED_PROTECTED_PAGES:
        return []
    result = []
    offset = {visit: 0 for visit in range(9)}
    while len(result) < 4:
        added = False
        for visit in SIGNED_VISIT_ORDER:
            available = candidates[visit]
            position = offset[visit]
            if position < len(available):
                left, right = available[position]
                result.append([visit, left, right])
                offset[visit] += 1
                added = True
                if len(result) == 4:
                    break
        if not added:
            break
    return result


def apply_signed_mask(seed_modes, swaps, mask):
    """Materialize a signed swap subset on a copy of its early seed map."""
    if (type(mask) is not int or mask < 0 or mask >= 1 << len(swaps)
            or not isinstance(seed_modes, list)):
        raise ValueError('invalid signed swap mask')
    modes = [visit.copy() for visit in seed_modes]
    for index, swap in enumerate(swaps):
        if mask & (1 << index):
            visit, left, right = swap
            modes[visit][left], modes[visit][right] = modes[visit][right], modes[visit][left]
    return modes


def _finite_vector(value, length, name):
    if (not isinstance(value, list) or len(value) != length
            or any(type(item) is not float or not math.isfinite(item) for item in value)):
        raise ValueError(f'invalid signed_choice {name}')
    return value.copy()


def _signed_sse(predicted, dense):
    return sum((predicted[index] - dense[index]) ** 2 for index in range(3))


def _predicted_signed_mask(seed, singles, dense):
    candidate_count = len(singles)
    seed_sse = _signed_sse(seed, dense)
    best_score = seed_sse
    best_mask = 0
    for mask in range(1, 1 << candidate_count):
        predicted = seed.copy()
        for index, single in enumerate(singles):
            if mask & (1 << index):
                predicted = [predicted[axis] + single[axis] - seed[axis]
                             for axis in range(3)]
        score = _signed_sse(predicted, dense)
        key = (score, mask.bit_count(), mask)
        best_key = (best_score, best_mask.bit_count(), best_mask)
        if key < best_key:
            best_score, best_mask = score, mask
    return best_mask if best_score < seed_sse else 0


def _measured_signed_winner(seed, singles, combined, proposal, dense):
    options = [(0, seed)]
    options.extend((1 << index, single) for index, single in enumerate(singles))
    if proposal.bit_count() > 1:
        options.append((proposal, combined))
    winner, _ = min(options, key=lambda item: (
        _signed_sse(item[1], dense), item[0].bit_count(), item[0]))
    return winner


def validate_signed_choice_fields(choice, expected_input=None, page_count=None):
    """Validate signed-choice wire shape and its deterministic prediction/scoring."""
    if not isinstance(choice, dict) or set(choice) != SIGNED_CHOICE_FIELDS:
        raise ValueError('invalid signed_choice fields')
    for name in ('inputs', 'top', 'runner'):
        values = choice[name]
        if (not isinstance(values, list) or len(values) != 3
                or any(type(token) is not int or not 0 <= token < 131072 for token in values)):
            raise ValueError(f'invalid signed_choice {name}')
    if any(top == runner for top, runner in zip(choice['top'], choice['runner'], strict=True)):
        raise ValueError('signed_choice top and runner must differ')
    if choice['inputs'][1:] != choice['top'][:2]:
        raise ValueError('signed_choice inputs are not dense self-greedy')
    if expected_input is not None:
        if type(expected_input) is not int or not 0 <= expected_input < 131072:
            raise ValueError('expected signed_choice input is outside token range')
        if choice['inputs'][0] != expected_input:
            raise ValueError('signed_choice first input does not match prompt token')

    dense = _finite_vector(choice['dense'], 3, 'dense')
    seed = _finite_vector(choice['seed'], 3, 'seed')
    if any(value < 0 for value in dense):
        raise ValueError('signed_choice dense margin is negative')
    swaps = choice['swaps']
    if (not isinstance(swaps, list) or len(swaps) > 4
            or any(not isinstance(swap, list) or len(swap) != 3
                   or any(type(value) is not int for value in swap) for swap in swaps)):
        raise ValueError('invalid signed_choice swaps')
    seen = defaultdict(set)
    for visit, left, right in swaps:
        if (not 0 <= visit < 9 or not SIGNED_PROTECTED_PAGES <= left < right
                or (page_count is not None and right >= page_count)
                or left in seen[visit] or right in seen[visit]):
            raise ValueError('invalid or overlapping signed_choice swap')
        seen[visit].update((left, right))
    singles = choice['singles']
    if not isinstance(singles, list) or len(singles) != len(swaps):
        raise ValueError('signed_choice singleton count does not match swaps')
    singles = [_finite_vector(vector, 3, 'single') for vector in singles]
    combined = choice['combined']
    proposal = choice['proposal']
    winner = choice['winner']
    max_mask = (1 << len(swaps)) - 1
    if type(proposal) is not int or not 0 <= proposal <= max_mask:
        raise ValueError('invalid signed_choice proposal mask')
    if type(winner) is not int or not 0 <= winner <= max_mask:
        raise ValueError('invalid signed_choice winner mask')
    if proposal.bit_count() > 1:
        combined = _finite_vector(combined, 3, 'combined')
    elif combined != []:
        raise ValueError('signed_choice combined must be empty for a seed or singleton proposal')

    expected_proposal = _predicted_signed_mask(seed, singles, dense)
    if proposal != expected_proposal:
        raise ValueError('signed_choice proposal does not match additive signed residual prediction')
    expected_winner = _measured_signed_winner(seed, singles, combined, proposal, dense)
    if winner != expected_winner:
        raise ValueError('signed_choice winner does not match measured candidate scores')
    return winner


def validate_signed_choice(choice, early_modes, out_modes, expected_input=None):
    """Bind the signed choice to the exact reciprocal recipe and materialized map."""
    winner = validate_signed_choice_fields(choice, expected_input)
    expected_swaps = signed_swap_recipe(early_modes, out_modes)
    if choice['swaps'] != expected_swaps:
        raise ValueError('signed_choice swaps differ from deterministic recipe')
    expected_modes = apply_signed_mask(early_modes, expected_swaps, winner)
    return winner, expected_modes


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

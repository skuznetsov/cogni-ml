"""Offline sensitivity grouping for already rotated, fully visible Dory2 KV.

Use an ideal per-vector allocation only to propose a common K/V row order
for each head. The actual allocation still uses the original Metal blocks.
No permutation table is consumed by the attention kernel.
"""
import numpy as np

from kv_mix import (BITS, BLOCK, CAP, COLD, FULL, HOT, PAGE, SLOTS, allocate,
                    block_costs, budget, layout_bytes)
from kv_residual import attention, require


def pooled_bytes(units):
    """Repeat each measured cold allocation at 256 Ki tokens, rounding every visit."""
    require(len(units) == len(SLOTS) and FULL % COLD == 0
            and all(isinstance(u, (int, np.integer)) and not isinstance(u, bool)
                    and 0 <= u <= COLD*16//BLOCK*2 for u in units)
            and sum(map(int, units)) <= budget(COLD)*len(SLOTS), 'Invalid pooled allocation')
    total = PAGE
    for u in units:
        cold = layout_bytes(FULL, int(u)*(FULL//COLD))
        total += HOT*4096 + ((cold+PAGE-1)//PAGE)*PAGE
    require(total <= CAP, 'Pooled allocation exceeds 256K byte cap')
    return total


def validate_order(order, rows):
    require(order.shape == (8, rows) and 0 < rows <= 65536
            and order.dtype == np.dtype('<u2') and (order[:, 0] == 0).all()
            and (np.sort(order, axis=1) == np.arange(rows)).all(),
            'Invalid head permutation or unpinned first row')


def group_order(pairs):
    """Stable lexicographic buckets by preferred (K bits, V bits), pinning row 0."""
    require(pairs.ndim == 3 and pairs.shape[::2] == (8, 2)
            and 0 < pairs.shape[1] <= 65536 and np.isin(pairs, BITS).all(),
            'Invalid per-vector precision pairs')
    order = np.zeros(pairs.shape[:2], dtype='<u2')
    keys = 3*pairs[:, 1:, 0] + pairs[:, 1:, 1]
    order[:, 1:] = 1 + np.argsort(keys, axis=1, kind='stable')
    return order


def permute(x, order):
    """Gather pairs by [head, new position] -> old position. Leave the hot tail intact."""
    rows = order.shape[1]
    validate_order(order, rows)
    require(x.ndim == 4 and x.shape[1:3] == (2, 8) and len(x) >= rows, 'Invalid KV shape')
    y = x.copy()
    y[:rows] = x[order.T, :, np.arange(8)].transpose(0, 2, 1, 3)
    return y


def permute_fits(fits, order):
    """The encoder fits each vector independently, so codes and corrections commute."""
    rows = order.shape[1]
    def gather(x):
        return permute(x.reshape(rows, 2, 8, -1), order).reshape(x.shape)
    return {b: tuple(gather(x) for x in fits[b]) for b in BITS}


def allocate_visits(costs, units, pooled):
    """Limit each visit separately or let the same total follow sensitivity."""
    if pooled:
        return allocate(np.stack(costs), len(costs)*units)
    return np.stack([allocate(c, units) for c in costs])


def group_visits(visits, pooled=True):
    """Estimate sensitivity per vector, then reassess actual blocks in their new order."""
    require(len(visits) == len(SLOTS), 'Incomplete grouped calibration')
    costs = [block_costs(q, kv, decoded, 1) for q, kv, decoded, _ in visits]
    pairs = allocate_visits(costs, budget(COLD)*BLOCK, pooled)
    orders = [group_order(p) for p in pairs]
    grouped_costs = []
    for order, (q, kv, decoded, _) in zip(orders, visits):
        grouped = permute(kv, order)
        require(np.allclose(attention(q, grouped), attention(q, kv), atol=1e-11, rtol=1e-11),
                'Cold permutation changed causal attention')
        grouped_costs.append(block_costs(q, grouped, [permute(x, order) for x in decoded]))
    plans = allocate_visits(grouped_costs, budget(COLD), pooled)
    pooled_bytes([int(((p-4)//2).sum()) for p in plans])
    return orders, plans

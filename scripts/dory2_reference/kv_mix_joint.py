"""Prefix-only local search for the exact joint mixed-KV attention loss."""

from __future__ import annotations

import math

import numpy as np

from kv_residual import attention


_BITS = (4, 6, 8)
_BLOCK = 32
_HEADS = 8
_WIDTH = 128
_INV_SQRT_WIDTH = 1.0 / math.sqrt(_WIDTH)


def _queries(q: np.ndarray) -> np.ndarray:
    steps = len(q)
    return q.astype(np.float64).reshape(steps, _HEADS, 3, _WIDTH).transpose(1, 0, 2, 3).reshape(
        _HEADS, -1, _WIDTH
    )


def _loss(numerator: np.ndarray, denominator: np.ndarray, target: np.ndarray) -> float:
    if not np.isfinite(denominator).all() or np.any(denominator <= 0):
        raise ValueError("candidate attention has a degenerate denominator")
    delta = numerator / denominator[:, None] - target
    return float(np.sum(delta * delta))


class _HeadModel:
    """Stable per-head candidate weights and values for all cold blocks."""

    def __init__(
        self,
        head: int,
        queries: np.ndarray,
        kv: np.ndarray,
        decoded: tuple[np.ndarray, np.ndarray, np.ndarray],
        cold: int,
        steps: int,
        target: np.ndarray,
    ) -> None:
        self.target = target
        self.blocks = cold // _BLOCK
        rows = len(kv)
        qcount = len(queries[head])
        visible = np.arange(rows)[None, :] <= (
            rows - steps + np.repeat(np.arange(steps), 3)
        )[:, None]

        original_keys = kv[:, 0, head].astype(np.float64)
        original_scores = (queries[head] @ original_keys.T) * _INV_SQRT_WIDTH
        original_scores[~visible] = -np.inf

        candidate_scores = []
        for candidate in decoded:
            keys = candidate[:, 0, head].astype(np.float64)
            scores = (queries[head] @ keys.T) * _INV_SQRT_WIDTH
            scores[~visible[:, :cold]] = -np.inf
            candidate_scores.append(scores)

        shift = original_scores.max(axis=1)
        for scores in candidate_scores:
            shift = np.maximum(shift, scores.max(axis=1))
        if not np.isfinite(shift).all():
            raise ValueError("attention row has no visible finite key")

        self.weight_blocks = np.empty((3, self.blocks, qcount, _BLOCK), dtype=np.float64)
        for level, scores in enumerate(candidate_scores):
            weights = np.exp(scores - shift[:, None])
            self.weight_blocks[level] = weights.reshape(qcount, self.blocks, _BLOCK).transpose(1, 0, 2)

        self.value_blocks = np.stack(
            [candidate[:, 1, head].astype(np.float64).reshape(self.blocks, _BLOCK, _WIDTH)
             for candidate in decoded]
        )

        hot_scores = original_scores[:, cold:]
        hot_weights = np.exp(hot_scores - shift[:, None])
        hot_values = kv[cold:, 1, head].astype(np.float64)
        self.base_denominator = hot_weights.sum(axis=1)
        self.base_numerator = hot_weights @ hot_values

    def state(self, key_levels: np.ndarray, value_levels: np.ndarray) -> _HeadState:
        return _HeadState(self, key_levels, value_levels)


class _HeadState:
    """Incremental exact attention state for one head and a block plan."""

    def __init__(self, model: _HeadModel, key_levels: np.ndarray, value_levels: np.ndarray) -> None:
        self.model = model
        self.key_levels = key_levels.astype(np.int8, copy=True)
        self.value_levels = value_levels.astype(np.int8, copy=True)
        blocks = np.arange(model.blocks)
        weights = model.weight_blocks[self.key_levels, blocks]
        values = model.value_blocks[self.value_levels, blocks]
        self.block_denominators = weights.sum(axis=2)
        self.block_numerators = weights @ values
        self.denominator = model.base_denominator + self.block_denominators.sum(axis=0)
        self.numerator = model.base_numerator + self.block_numerators.sum(axis=0)
        self.sse = _loss(self.numerator, self.denominator, model.target)

    def replacement(self, block: int, side: int, level: int) -> float:
        if side == 0:
            weights = self.model.weight_blocks[level, block]
            values = self.model.value_blocks[self.value_levels[block], block]
        else:
            weights = self.model.weight_blocks[self.key_levels[block], block]
            values = self.model.value_blocks[level, block]
        denominator = weights.sum(axis=1)
        numerator = weights @ values
        candidate_denominator = self.denominator - self.block_denominators[block] + denominator
        candidate_numerator = self.numerator - self.block_numerators[block] + numerator
        return _loss(candidate_numerator, candidate_denominator, self.model.target)

    def replace(self, block: int, side: int, level: int) -> None:
        if side == 0:
            self.key_levels[block] = level
        else:
            self.value_levels[block] = level
        weights = self.model.weight_blocks[self.key_levels[block], block]
        values = self.model.value_blocks[self.value_levels[block], block]
        denominator = weights.sum(axis=1)
        numerator = weights @ values
        self.denominator += denominator - self.block_denominators[block]
        self.numerator += numerator - self.block_numerators[block]
        self.block_denominators[block] = denominator
        self.block_numerators[block] = numerator
        self.sse = _loss(self.numerator, self.denominator, self.model.target)


class _JointModel:
    """Exact joint causal attention objective, factored by KV head."""

    def __init__(self, q: np.ndarray, kv: np.ndarray, decoded: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        steps, cold = len(q), len(decoded[0])
        queries = _queries(q)
        reference = attention(q, kv)
        shaped_reference = reference.reshape(steps, _HEADS, 3, _WIDTH).transpose(1, 0, 2, 3).reshape(
            _HEADS, -1, _WIDTH
        )
        self.heads = [
            _HeadModel(head, queries, kv, decoded, cold, steps, shaped_reference[head])
            for head in range(_HEADS)
        ]

    def score(self, plan: np.ndarray) -> float:
        levels = ((plan.astype(np.int16) - 4) // 2).astype(np.int8)
        return sum(
            self.heads[head].state(levels[head, :, 0], levels[head, :, 1]).sse
            for head in range(_HEADS)
        )


def _validate(
    q: np.ndarray,
    kv: np.ndarray,
    decoded: tuple[np.ndarray, np.ndarray, np.ndarray],
    plan: np.ndarray,
    units: int,
    rounds: int,
) -> tuple[int, int]:
    if not isinstance(q, np.ndarray) or q.dtype != np.float32 or q.ndim != 3 or q.shape[1:] != (24, _WIDTH):
        raise ValueError("q must be float32 [steps, 24, 128]")
    if not isinstance(kv, np.ndarray) or kv.dtype != np.float16 or kv.ndim != 4 or kv.shape[1:] != (2, _HEADS, _WIDTH):
        raise ValueError("kv must be float16 [rows, 2, 8, 128]")
    if not (1 <= len(q) <= len(kv)) or not np.isfinite(q).all() or not np.isfinite(kv).all():
        raise ValueError("q and kv must be finite with at least one causal row")
    if not isinstance(decoded, (list, tuple)) or len(decoded) != 3:
        raise ValueError("decoded must contain P4, P6, and P8 cold prefixes")
    cold = len(decoded[0])
    if cold <= 0 or cold % _BLOCK or cold > len(kv) - len(q):
        raise ValueError("decoded cold rows must be block aligned and precede the query suffix")
    for candidate in decoded:
        if (not isinstance(candidate, np.ndarray) or candidate.dtype != np.float16 or
                candidate.shape != (cold, 2, _HEADS, _WIDTH) or not np.isfinite(candidate).all()):
            raise ValueError("each decoded arm must be finite float16 [cold, 2, 8, 128]")
    expected = (_HEADS, cold // _BLOCK, 2)
    if not isinstance(plan, np.ndarray) or plan.dtype != np.uint8 or plan.shape != expected:
        raise ValueError("plan must be uint8 [8, cold//32, 2]")
    if not np.isin(plan, _BITS).all():
        raise ValueError("plan entries must be 4, 6, or 8")
    if (isinstance(units, (bool, np.bool_)) or not isinstance(units, (int, np.integer)) or
            not 0 <= int(units) <= 2 * plan.size):
        raise ValueError("units must be a nonnegative integer within the plan capacity")
    if (isinstance(rounds, (bool, np.bool_)) or not isinstance(rounds, (int, np.integer)) or int(rounds) < 0):
        raise ValueError("rounds must be a nonnegative integer")
    used = int(((plan.astype(np.int16) - 4) // 2).sum())
    if used > int(units):
        raise ValueError("initial plan exceeds the byte cap")
    return cold, used


def _best_head_moves(state: _HeadState) -> dict[int, tuple[float, int, int, int]]:
    """Best exact one-coordinate move per signed unit delta for one head."""
    best: dict[int, tuple[float, int, int, int]] = {}
    for block in range(state.model.blocks):
        for side in range(2):
            current = int(state.key_levels[block] if side == 0 else state.value_levels[block])
            for level in range(3):
                delta_units = level - current
                if not delta_units:
                    continue
                score_delta = state.replacement(block, side, level) - state.sse
                old = best.get(delta_units)
                candidate = (score_delta, block, side, level)
                if old is None or candidate < old:
                    best[delta_units] = (score_delta, block, side, level)
    return best


def _best_cross_head_swap(
    moves: list[dict[int, tuple[float, int, int, int]]],
) -> tuple[tuple[float, int, int, int, int], tuple[float, int, int, int, int]] | None:
    best_pair = None
    best_delta = 0.0
    for amount in (1, 2):
        for first in range(_HEADS):
            up = moves[first].get(amount)
            if up is None:
                continue
            for second in range(_HEADS):
                if first == second:
                    continue
                down = moves[second].get(-amount)
                if down is None:
                    continue
                total = up[0] + down[0]
                if total < best_delta:
                    best_delta = total
                    best_pair = (
                        (up[0], first, up[1], up[2], up[3]),
                        (down[0], second, down[1], down[2], down[3]),
                    )
    return best_pair


def refine(
    q: np.ndarray,
    kv: np.ndarray,
    decoded: tuple[np.ndarray, np.ndarray, np.ndarray],
    plan: np.ndarray,
    units: int,
    *,
    rounds: int = 2,
) -> np.ndarray:
    """Improve a prefix-only mixed plan against exact joint causal attention.

    ``units`` is the total P6/P8 upgrade count: P4 costs zero, P6 one, P8 two.
    Each round performs a deterministic coordinate pass followed by up to eight
    exact budget-neutral swaps between different heads. The input plan is never
    mutated, and no queries outside ``q`` or rows outside ``kv`` are consulted.
    """
    cold, used = _validate(q, kv, decoded, plan, units, rounds)
    result = plan.copy()
    if int(rounds) == 0 or int(units) == 0:
        return result

    decoded_arms = tuple(decoded)
    model = _JointModel(q, kv, decoded_arms)
    levels = ((result.astype(np.int16) - 4) // 2).astype(np.int8)
    states = [model.heads[head].state(levels[head, :, 0], levels[head, :, 1]) for head in range(_HEADS)]
    blocks = cold // _BLOCK

    for _ in range(int(rounds)):
        for head in range(_HEADS):
            state = states[head]
            for block in range(blocks):
                for side in range(2):
                    current = int(levels[head, block, side])
                    best_level = current
                    best_score = state.sse
                    for level in range(3):
                        if level == current or used + level - current > int(units):
                            continue
                        score = state.replacement(block, side, level)
                        if score < best_score:
                            best_score, best_level = score, level
                    if best_level != current:
                        state.replace(block, side, best_level)
                        levels[head, block, side] = best_level
                        result[head, block, side] = _BITS[best_level]
                        used += best_level - current

        moves = [_best_head_moves(state) for state in states]
        for _swap in range(8):
            pair = _best_cross_head_swap(moves)
            if pair is None:
                break
            first, second = pair
            changed_heads = []
            for _, head, block, side, level in (first, second):
                old = int(levels[head, block, side])
                states[head].replace(block, side, level)
                levels[head, block, side] = level
                result[head, block, side] = _BITS[level]
                used += level - old
                changed_heads.append(head)
            for head in changed_heads:
                moves[head] = _best_head_moves(states[head])

    if used > int(units):
        raise AssertionError("refined plan exceeds the byte cap")
    return result

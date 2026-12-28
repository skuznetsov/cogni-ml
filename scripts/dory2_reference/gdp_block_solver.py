"""Offline exact block selection for Dory GDP V Q4_K alternatives.

Each call to :meth:`BlockObjective.add` contributes one prompt/visit. Its
normalized squared error is weighted equally with every other added visit.
The design tensor is consumed in small row tiles; only float64 normal
equations are retained, so callers can release each capture immediately.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np

GROUPS = 8
WIDTH = 3072
ROWS_PER_STEP = 3072
STEPS = 3
TOTAL_ROWS = ROWS_PER_STEP * STEPS
Q4K_BLOCK_BYTES = 144
Q4K_BLOCK_WIDTH = 256
Q4K_ROW_BYTES = (WIDTH // Q4K_BLOCK_WIDTH) * Q4K_BLOCK_BYTES
Q4K_MATRIX_BYTES = TOTAL_ROWS * Q4K_ROW_BYTES
GROUP_ROWS = ROWS_PER_STEP // GROUPS
_TILE_ROWS = 16
_SEARCH_BLOCK_SIZE = 8192


def _choices(chosen: Iterable[int], alternatives: int) -> list[int]:
    try:
        values = list(chosen)
    except TypeError as exc:
        raise ValueError("chosen must contain eight alternative indices") from exc
    if len(values) != GROUPS:
        raise ValueError(f"chosen must contain exactly {GROUPS} indices")
    result: list[int] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError("alternative indices must be integers")
        index = int(value)
        if not 0 <= index < alternatives:
            raise ValueError("alternative index is out of range")
        result.append(index)
    return result


def _float_array(name: str, value: object) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind != "f":
        raise ValueError(f"{name} must have a real floating-point dtype")
    return array


class BlockObjective:
    """Accumulate and solve a normalized eight-group block objective.

    Alternative zero is the unmodified base. For alternatives 1 through
    ``P - 1``, ``deltas[group, alternative - 1]`` is added to the measured
    base output. ``target`` is the corresponding teacher output. The score
    is the mean over calls to :meth:`add` of

    ``sum((base + selected_deltas - target)**2) / sum(target**2)``.

    ``solve(penalty)`` returns that mean plus ``penalty`` times the number
    of non-base groups. Ties use the lexicographically first choice list.
    """

    def __init__(self, alternatives: int):
        if isinstance(alternatives, (bool, np.bool_)) or not isinstance(
                alternatives, (int, np.integer)):
            raise ValueError("alternatives must be an integer from 2 through 5")
        alternatives = int(alternatives)
        if not 2 <= alternatives <= 5:
            raise ValueError("alternatives must be an integer from 2 through 5")
        self.alternatives = alternatives
        self._variables = GROUPS * (alternatives - 1)
        self._gram = np.zeros((self._variables, self._variables), dtype=np.float64)
        self._linear = np.zeros(self._variables, dtype=np.float64)
        self._constant = 0.0
        self._records = 0

    def add(self, base: object, deltas: object, target: object) -> "BlockObjective":
        """Accumulate one prompt/visit without retaining its input arrays."""
        base_array = _float_array("base", base)
        delta_array = _float_array("deltas", deltas)
        target_array = _float_array("target", target)
        if (base_array.ndim != 2 or target_array.ndim != 2
                or base_array.shape != target_array.shape
                or base_array.shape[0] < 1 or base_array.shape[1] != WIDTH):
            raise ValueError(f"base and target must both have shape [N,{WIDTH}] with N > 0")
        rows = base_array.shape[0]
        expected = (GROUPS, self.alternatives - 1, rows, WIDTH)
        if delta_array.shape != expected:
            raise ValueError(f"deltas must have shape {expected}")

        variables = self._variables
        gram = np.zeros((variables, variables), dtype=np.float64)
        linear = np.zeros(variables, dtype=np.float64)
        constant = 0.0
        teacher_energy = 0.0

        # Accumulate raw sufficient statistics first, then normalize the
        # complete prompt/visit by its own teacher energy.
        with np.errstate(over="ignore", invalid="ignore"):
            for first in range(0, rows, _TILE_ROWS):
                last = min(first + _TILE_ROWS, rows)
                base_tile = base_array[first:last]
                delta_tile = delta_array[:, :, first:last, :]
                target_tile = target_array[first:last]
                if (not np.isfinite(base_tile).all()
                        or not np.isfinite(delta_tile).all()
                        or not np.isfinite(target_tile).all()):
                    raise ValueError("base, deltas, and target must be finite")

                base64 = base_tile.astype(np.float64, copy=False)
                target64 = target_tile.astype(np.float64, copy=False)
                error = base64 - target64
                delta64 = delta_tile.astype(np.float64, copy=False).reshape(variables, -1)
                error_flat = error.reshape(-1)

                teacher_energy += float(np.dot(target64.reshape(-1), target64.reshape(-1)))
                constant += float(np.dot(error_flat, error_flat))
                linear += delta64 @ error_flat
                gram += delta64 @ delta64.T

        if not np.isfinite(teacher_energy) or teacher_energy <= 0.0:
            raise ValueError("target must have finite, positive squared energy")
        if (not np.isfinite(constant) or not np.isfinite(linear).all()
                or not np.isfinite(gram).all()):
            raise ValueError("normal-equation accumulation overflowed")

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            normalized_constant = constant / teacher_energy
            normalized_linear = linear / teacher_energy
            normalized_gram = gram / teacher_energy
        if (not np.isfinite(normalized_constant)
                or not np.isfinite(normalized_linear).all()
                or not np.isfinite(normalized_gram).all()):
            raise ValueError("normalized objective overflowed")

        # Commit only after the entire record has passed validation.
        next_gram = self._gram + normalized_gram
        next_linear = self._linear + normalized_linear
        next_constant = self._constant + normalized_constant
        if (not np.isfinite(next_gram).all() or not np.isfinite(next_linear).all()
                or not np.isfinite(next_constant)):
            raise ValueError("objective accumulator overflowed")
        self._gram = next_gram
        self._linear = next_linear
        self._constant = next_constant
        self._records += 1
        return self

    def _require_records(self) -> None:
        if self._records == 0:
            raise ValueError("add at least one prompt/visit before scoring")

    def _tables(self) -> tuple[list[np.ndarray], list[tuple[int, int, np.ndarray]]]:
        p = self.alternatives
        stride = p - 1
        unary: list[np.ndarray] = []
        for group in range(GROUPS):
            table = np.zeros(p, dtype=np.float64)
            for alternative in range(1, p):
                variable = group * stride + alternative - 1
                table[alternative] = (2.0 * self._linear[variable]
                                      + self._gram[variable, variable])
            unary.append(table)

        pairwise: list[tuple[int, int, np.ndarray]] = []
        for first in range(GROUPS):
            first_offset = first * stride
            for second in range(first + 1, GROUPS):
                second_offset = second * stride
                table = np.zeros((p, p), dtype=np.float64)
                for a in range(1, p):
                    i = first_offset + a - 1
                    for b in range(1, p):
                        j = second_offset + b - 1
                        table[a, b] = self._gram[i, j] + self._gram[j, i]
                pairwise.append((first, second, table))
        return unary, pairwise

    def score(self, chosen: Iterable[int]) -> float:
        """Return mean normalized SSE for a choice, excluding any penalty."""
        self._require_records()
        choice = _choices(chosen, self.alternatives)
        unary, pairwise = self._tables()
        total = self._constant
        for group, alternative in enumerate(choice):
            total += unary[group][alternative]
        for first, second, table in pairwise:
            total += table[choice[first], choice[second]]
        score = total / self._records
        if not np.isfinite(score):
            raise ValueError("objective score overflowed")
        # A mathematically zero residual can be a tiny negative number after
        # cancellation in the quadratic form.
        return max(0.0, float(score))

    def solve(self, penalty: float = 0.0) -> tuple[list[int], float]:
        """Exhaustively solve all ``P**8`` assignments in bounded blocks.

        The returned score includes ``penalty * non_base_group_count``.
        """
        self._require_records()
        if isinstance(penalty, (bool, np.bool_)) or not isinstance(
                penalty, (int, float, np.integer, np.floating)):
            raise ValueError("penalty must be a finite non-negative number")
        penalty = float(penalty)
        if not np.isfinite(penalty) or penalty < 0.0:
            raise ValueError("penalty must be a finite non-negative number")

        unary, pairwise = self._tables()
        assignment_count = self.alternatives ** GROUPS
        best_choice: list[int] | None = None
        best_score = np.inf
        stride = self.alternatives - 1

        for first_index in range(0, assignment_count, _SEARCH_BLOCK_SIZE):
            last_index = min(first_index + _SEARCH_BLOCK_SIZE, assignment_count)
            encoded = np.arange(first_index, last_index, dtype=np.int64)
            digits = np.empty((len(encoded), GROUPS), dtype=np.int8)
            work = encoded.copy()
            for group in range(GROUPS - 1, -1, -1):
                digits[:, group] = work % self.alternatives
                work //= self.alternatives

            values = np.full(len(encoded), self._constant, dtype=np.float64)
            for group in range(GROUPS):
                values += unary[group][digits[:, group]]
            for first, second, table in pairwise:
                values += table[digits[:, first], digits[:, second]]
            values /= self._records
            if penalty:
                values += penalty * np.count_nonzero(digits, axis=1)
            if not np.isfinite(values).all():
                raise ValueError("objective score overflowed during exhaustive search")

            local_index = int(np.argmin(values))
            local_score = float(values[local_index])
            # Blocks and assignments are visited in lexicographic order.
            # Strict comparison therefore preserves the first exact tie.
            if local_score < best_score:
                best_score = local_score
                best_choice = [int(value) for value in digits[local_index]]

        assert best_choice is not None
        return best_choice, max(0.0, best_score)


def splice_q4k_rows(base_blob: object, alternative_blobs: Iterable[object],
                    chosen: Iterable[int]) -> bytes:
    """Splice selected full Q4_K rows across all three GDP V steps.

    Each of the eight choices controls 384 adjacent rows within each
    3072-row step. A row is copied as all 1728 bytes, including its Q4_K
    scales, minima, and packed codes. Choice zero selects ``base_blob``;
    choices 1..P-1 index ``alternative_blobs``.
    """
    try:
        alternatives = list(alternative_blobs)
    except TypeError as exc:
        raise ValueError("alternative_blobs must be an iterable of Q4_K blobs") from exc
    if not 1 <= len(alternatives) <= 4:
        raise ValueError("provide between one and four alternative Q4_K blobs")
    choice = _choices(chosen, len(alternatives) + 1)

    try:
        base = bytes(base_blob)
    except (TypeError, ValueError) as exc:
        raise ValueError("base_blob must be bytes-like") from exc
    if len(base) != Q4K_MATRIX_BYTES:
        raise ValueError(f"base_blob must be exactly {Q4K_MATRIX_BYTES} bytes")
    sources = [memoryview(base)]
    for index, blob in enumerate(alternatives):
        try:
            raw = bytes(blob)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"alternative blob {index} must be bytes-like") from exc
        if len(raw) != Q4K_MATRIX_BYTES:
            raise ValueError(f"alternative blob {index} must be exactly {Q4K_MATRIX_BYTES} bytes")
        sources.append(memoryview(raw))

    output = bytearray(base)
    for step in range(STEPS):
        step_row = step * ROWS_PER_STEP
        for group, alternative in enumerate(choice):
            if alternative == 0:
                continue
            first_row = step_row + group * GROUP_ROWS
            last_row = first_row + GROUP_ROWS
            first_byte = first_row * Q4K_ROW_BYTES
            last_byte = last_row * Q4K_ROW_BYTES
            output[first_byte:last_byte] = sources[alternative][first_byte:last_byte]
    return bytes(output)

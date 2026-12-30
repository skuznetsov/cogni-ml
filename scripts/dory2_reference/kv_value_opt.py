"""Choose per-channel P4 value exceptions using calibrated attention output SSE.

The returned error is the full [query, value-channel] error matrix after the
selected P4 exceptions. Exception indices for rows outside P4 are zero-filled
and ignored; those rows do not consume an exception budget.
"""

import numpy as np


MAX_EXCEPTIONS = 23


def _sse(error):
    return float(np.einsum("ij,ij->", error, error, dtype=np.float64))


def _apply_exceptions(error, weights, p4_delta, rows, indices):
    """Apply all P4-to-original channel replacements to a fresh error copy."""
    result = error.copy()
    for row in rows:
        channels = indices[row]
        if channels.size:
            result[:, channels] -= weights[:, row, None] * p4_delta[row, channels][None, :]
    return result


def optimize(weights, error_p8, values, p8, p4, modes, n, sweeps=1, ridge=0.0):
    """Select ``n`` exact value channels per P4 row using output-aware SSE.

    Args:
        weights: Cold calibrated P8-K softmax weights, shape ``[Q, R]``.
        error_p8: P8-K and P8-V output error, shape ``[Q, C]``.
        values: Original FP16 V rows, shape ``[R, C]``.
        p8: Independently decoded P8 V rows, shape ``[R, C]``.
        p4: Decoded P4 V rows before exceptions, shape ``[R, C]``.
        modes: Integer row modes: 0=P8, 1=P4, 2=exact FP16.
        n: Number of distinct FP16 channel exceptions for every P4 row,
            from 0 through 23.
        sweeps: Number of deterministic row-coordinate reoptimization passes.
        ridge: Finite nonnegative weight on the local uncorrected P4 V error
            energy. The returned error and no-worse guard still use true output
            SSE, regardless of this coordinate-selection preference.

    Returns:
        ``(indices, error)`` where ``indices`` is int32 with shape ``[R, n]``
        and ``error`` is the float64 final output error matrix with shape
        ``[Q, C]``. Non-P4 rows have zero-filled indices.

    Selection targets total attention-output SSE. The starting
    allocation takes the largest absolute P4 V errors in each P4 row, then
    each sweep exactly reselects that row's ``n`` channels against the current
    full residual. Every row update is the best fixed-size channel set for
    that coordinate under the chosen ridge penalty. The initial result is
    retained if roundoff or later updates would raise calibration SSE.
    """
    if not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)):
        raise ValueError("n must be an integer")
    if not isinstance(sweeps, (int, np.integer)) or isinstance(sweeps, (bool, np.bool_)):
        raise ValueError("sweeps must be an integer")
    if (not isinstance(ridge, (int, float, np.integer, np.floating)) or
            isinstance(ridge, (bool, np.bool_))):
        raise ValueError("ridge must be a finite nonnegative number")
    n = int(n)
    sweeps = int(sweeps)
    ridge = float(ridge)
    if not 0 <= n <= MAX_EXCEPTIONS:
        raise ValueError(f"n must be between 0 and {MAX_EXCEPTIONS}")
    if sweeps < 0:
        raise ValueError("sweeps must be nonnegative")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("ridge must be a finite nonnegative number")

    weights = np.asarray(weights, dtype=np.float64)
    error_p8 = np.asarray(error_p8, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    p8 = np.asarray(p8, dtype=np.float64)
    p4 = np.asarray(p4, dtype=np.float64)
    modes = np.asarray(modes)

    if values.ndim != 2:
        raise ValueError("values must have shape [R, C]")
    row_count, channel_count = values.shape
    if row_count == 0 or channel_count == 0:
        raise ValueError("values must contain at least one row and channel")
    if n > channel_count:
        raise ValueError("n cannot exceed the value channel count")
    if p8.shape != values.shape or p4.shape != values.shape:
        raise ValueError("p8 and p4 must have the same shape as values")
    if weights.ndim != 2 or weights.shape[1] != row_count:
        raise ValueError("weights must have shape [Q, R]")
    query_count = weights.shape[0]
    if error_p8.shape != (query_count, channel_count):
        raise ValueError("error_p8 must have shape [Q, C]")
    if modes.shape != (row_count,) or modes.dtype.kind not in "iu":
        raise ValueError("modes must be an integer vector with shape [R]")
    if np.any((modes < 0) | (modes > 2)):
        raise ValueError("modes entries must be 0 (P8), 1 (P4), or 2 (exact)")
    if not all(np.isfinite(array).all() for array in (weights, error_p8, values, p8, p4)):
        raise ValueError("inputs must be finite")

    # Cast before subtraction: FP16 subtraction can erase small terms when the
    # operands have very different magnitudes. error_p8 already includes P8 V,
    # so mixed-mode rows are added as deltas from that P8 V baseline.
    p4_delta = p4 - values
    p4_rows = np.flatnonzero(modes == 1)
    exact_rows = np.flatnonzero(modes == 2)

    baseline = error_p8.copy()
    if p4_rows.size:
        baseline += weights[:, p4_rows] @ (p4[p4_rows] - p8[p4_rows])
    if exact_rows.size:
        baseline += weights[:, exact_rows] @ (values[exact_rows] - p8[exact_rows])

    indices = np.zeros((row_count, n), dtype=np.int32)
    if n == 0 or not p4_rows.size:
        return indices, baseline

    # Deterministic initial allocation: largest absolute V reconstruction
    # errors, with stable channel-index tie breaking.
    for row in p4_rows:
        indices[row] = np.argsort(-np.abs(p4_delta[row]), kind="stable")[:n]
    residual = _apply_exceptions(baseline, weights, p4_delta, p4_rows, indices)
    initial_indices = indices.copy()
    initial_error = residual.copy()
    best_indices = indices.copy()
    best_error = residual.copy()
    best_sse = _sse(best_error)

    for _ in range(sweeps):
        previous = indices.copy()
        for row in p4_rows:
            old_channels = indices[row]
            row_weights = weights[:, row]
            row_delta = p4_delta[row]

            # Remove this row's current choice, then rank every possible
            # replacement by its exact marginal reduction in full output SSE.
            residual[:, old_channels] += row_weights[:, None] * row_delta[old_channels][None, :]
            dots = row_weights @ residual
            weight_norm = float(row_weights @ row_weights)
            gains = 2.0 * row_delta * dots - (row_delta * row_delta) * weight_norm
            gains += ridge * weight_norm * row_delta * row_delta
            selected = np.argsort(-gains, kind="stable")[:n].astype(np.int32, copy=False)
            indices[row] = selected
            residual[:, selected] -= row_weights[:, None] * row_delta[selected][None, :]

        candidate_sse = _sse(residual)
        if candidate_sse <= best_sse:
            best_sse = candidate_sse
            best_indices = indices.copy()
            best_error = residual.copy()
        else:
            # Numerical guard: restore the best complete row allocation.
            indices = best_indices.copy()
            residual = best_error.copy()
            break
        if np.array_equal(indices, previous):
            break

    # Rebuild from the baseline so the returned matrix is a direct consequence
    # of the returned indices, not accumulated coordinate-update roundoff.
    final_error = _apply_exceptions(baseline, weights, p4_delta, p4_rows, best_indices)
    if _sse(final_error) > _sse(initial_error):
        return initial_indices, initial_error
    return best_indices, final_error

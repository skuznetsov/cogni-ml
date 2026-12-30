"""Fit FP16 affine moments for Dory2 Gaussian P8 with exact exceptions."""

from __future__ import annotations

import numpy as np

from kv_value_codec import _P8_LUT


_POSITIVE_LUT = _P8_LUT[:128]
_POSITIVE_BOUNDARIES = (_POSITIVE_LUT[:-1] + _POSITIVE_LUT[1:]) * np.float32(0.5)
_WIDTH = 128
_BATCH = 1024
# Include unit scale and search beyond it to reduce Gaussian tail error.
_SCALE_GRID = np.arange(19, 35, dtype=np.float32) / 20


def reconstruct(codes: np.ndarray, moments: np.ndarray) -> np.ndarray:
    """Decode codes with separate Float32 multiply/add followed by FP16."""
    if (not isinstance(codes, np.ndarray) or codes.dtype != np.uint8 or
            codes.ndim != 2 or codes.shape[1] != _WIDTH):
        raise ValueError("codes must be uint8 [N, 128]")
    if (not isinstance(moments, np.ndarray) or moments.dtype != np.float16 or
            moments.shape != (len(codes), 2)):
        raise ValueError("moments must be float16 [N, 2]")
    mean = moments[:, 0].astype(np.float32)[:, None]
    scale = moments[:, 1].astype(np.float32)[:, None]
    product = np.multiply(scale, _P8_LUT[codes], dtype=np.float32)
    return np.add(mean, product, dtype=np.float32).astype(np.float16)


def _base_moments(source: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Match the scalar reference's Float64 accumulation, then round stored
    # affine parameters before scoring their FP16 reconstructions.
    source64 = source.astype(np.float64)
    mean64 = np.mean(source64, axis=1)
    centered64 = source64 - mean64[:, None]
    scale64 = np.sqrt(np.mean(centered64 * centered64, axis=1))
    moments = np.stack((mean64, scale64), axis=1).astype(np.float16)
    return moments[:, 0], moments[:, 1]


def _best_parameters(source: np.ndarray, counts: tuple[int, ...]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    mean, base = _base_moments(source)
    center = source - mean.astype(np.float32)[:, None]
    scales = np.minimum(base.astype(np.float32)[:, None] * _SCALE_GRID, 65504.).astype(np.float16)
    scale32 = scales.astype(np.float32)[:, :, None]
    normalized = np.divide(np.abs(center[:, None, :]), scale32,
                           out=np.zeros((len(mean), len(_SCALE_GRID), _WIDTH), dtype=np.float32),
                           where=scale32 != 0)
    positive = np.searchsorted(_POSITIVE_BOUNDARIES, normalized, side="left")
    magnitude = scale32 * _POSITIVE_LUT[positive]
    product = np.copysign(magnitude, center[:, None, :])
    with np.errstate(over="ignore"):
        decoded = (mean.astype(np.float32)[:, None, None] + product).astype(np.float16)
    squared = (source[:, None, :] - decoded.astype(np.float32)) ** 2
    # Partition once at every cutoff, excluding the exact channels from cost.
    cuts = [_WIDTH - count for count in counts if 0 < count < _WIDTH]
    if cuts:
        squared.partition(cuts, axis=2)
    best = {}
    rows = np.arange(len(source))
    for count in counts:
        scores = squared[:, :, :_WIDTH-count].sum(axis=2, dtype=np.float64)
        index = np.argmin(scores, axis=1)
        selected = scales[rows, index]
        # A constant decoder is always finite for extreme FP16 inputs.
        selected[~np.isfinite(scores[rows, index])] = 0
        best[count] = mean, selected
    return best


def _quantize(source: np.ndarray, mean: np.ndarray,
              scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean32 = mean.astype(np.float32)
    scale32 = scale.astype(np.float32)
    center = source - mean32[:, None]
    normalized = np.divide(center, scale32[:, None], out=np.zeros_like(source),
                           where=scale32[:, None] != 0)
    positive = np.searchsorted(_POSITIVE_BOUNDARIES, np.abs(normalized), side="left").clip(0, 127)
    codes = np.where(center < 0.0, 255 - positive, positive).astype(np.uint8)
    moments = np.stack((mean, scale), axis=1)
    with np.errstate(over="ignore"):
        decoded = reconstruct(codes, moments)
    return codes, decoded.astype(np.float32)


def fit(values: np.ndarray, counts: tuple[int, ...] = (2, 4)) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fit each FP16 ``[N, 128]`` vector for each requested exact budget.

    The returned value maps each exception count to ``(codes, moments,
    indices)`` with dtypes uint8, float16, and uint8. Indices are distinct,
    ascending channel IDs and always have the requested width. Codes at those
    positions are ignored by a decoder that applies the exact overrides.
    """
    if (not isinstance(values, np.ndarray) or values.dtype != np.float16 or
            values.ndim != 2 or values.shape[1] != _WIDTH):
        raise ValueError("values must be float16 [N, 128]")
    if not np.isfinite(values).all():
        raise ValueError("values must contain only finite FP16 values")
    try:
        requested = tuple(counts)
    except TypeError as error:
        raise ValueError("counts must be an iterable of unique integer exception counts") from error
    if any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or
           not 0 <= int(n) <= _WIDTH for n in requested):
        raise ValueError("exception counts must be integers in 0..128")
    requested = tuple(int(n) for n in requested)
    if len(set(requested)) != len(requested):
        raise ValueError("exception counts must be unique")

    rows = len(values)
    result = {
        count: (np.empty((rows, _WIDTH), dtype=np.uint8),
                np.empty((rows, 2), dtype=np.float16),
                np.empty((rows, count), dtype=np.uint8))
        for count in requested
    }
    if not rows or not requested:
        return result

    for first in range(0, rows, _BATCH):
        last = min(first + _BATCH, rows)
        source = np.ascontiguousarray(values[first:last], dtype=np.float32)
        parameters = _best_parameters(source, requested)
        for count in requested:
            mean, scale = parameters[count]
            codes, decoded = _quantize(source, mean, scale)
            if count:
                errors = np.abs(source - decoded)
                selected = np.argpartition(errors, _WIDTH - count, axis=1)[:, -count:]
                selected.sort(axis=1)
                indices = selected.astype(np.uint8)
            else:
                indices = np.empty((last - first, 0), dtype=np.uint8)
            out_codes, out_moments, out_indices = result[count]
            out_codes[first:last] = codes
            out_moments[first:last, 0] = mean
            out_moments[first:last, 1] = scale
            out_indices[first:last] = indices
    return result

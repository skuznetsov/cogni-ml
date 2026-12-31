"""CPU reference for mixed Gaussian QBit P4/P6/P8 Dory2 KV blocks.

Each vector stores FP16 mean and scale, two exact FP16 channel corrections,
and packed Gaussian codes. A slot starts with an exact FP16 copy of row zero,
then a tagged absolute-offset directory, then block payloads in
``[head, block, side]`` order.
"""

from __future__ import annotations

import struct
from collections.abc import Mapping

import numpy as np

from kv_value_codec import _P4_LUT, _P8_LUT


_SIDES = 2
_HEADS = 8
_WIDTH = 128
_BLOCK_ROWS = 32
_EXACT_ROW_BYTES = _SIDES * _HEADS * _WIDTH * 2
_FAST_SCALE_GRID = np.array([0.70, 0.90, 1.00, 1.20, 1.45], dtype=np.float32)
_FULL_SCALE_GRID = np.array(
    [0.55, 0.65, 0.75, 0.85, 0.95, 1.00, 1.10, 1.20, 1.35, 1.50, 1.70, 1.95],
    dtype=np.float32,
)
_REFINE_FACTORS = np.array([0.94, 0.98, 1.02, 1.06], dtype=np.float32)
_POSITIVE_BOUNDARIES = ((_P8_LUT[:127] + _P8_LUT[1:128]) * np.float32(0.5)).astype(np.float32)

# Exact P6 positive prefix centroids from QwenQBitGaussianCodec. Negative
# values use the codec's exact reflection rule.
_P6_POSITIVE_BITS = np.array(
    [
        0x3CA13BF4, 0x3D71FA9C, 0x3DC9DCD5, 0x3E0D8782,
        0x3E365B21, 0x3E5F7B2C, 0x3E847D3D, 0x3E997688,
        0x3EAEB43F, 0x3EC44216, 0x3EDA2CEE, 0x3EF08319,
        0x3F03AA56, 0x3F0F59FC, 0x3F1B5B0A, 0x3F27B9D1,
        0x3F3484F0, 0x3F41CE0E, 0x3F4FAB03, 0x3F5E37B8,
        0x3F6D9967, 0x3F7E04AD, 0x3F87E447, 0x3F91B0CF,
        0x3F9CCC1B, 0x3FA9D54E, 0x3FB9C094, 0x3FCDF6E5,
        0x3FE889ED, 0x40065D39, 0x402059AC, 0x4048B7DD,
    ],
    dtype="<u4",
).view("<f4")
_P6_LUT = np.concatenate((_P6_POSITIVE_BITS, -_P6_POSITIVE_BITS[::-1])).astype("<f4")

# Public flat lookup contract: P4[16], then P6[64], then P8[256].
LUT = np.concatenate((_P4_LUT, _P6_LUT, _P8_LUT)).astype("<f4", copy=False)
LUT.flags.writeable = False
_LUTS = {4: LUT[0:16], 6: LUT[16:80], 8: LUT[80:336]}
_LUT_OFFSETS = {4: 0, 6: 16, 8: 80}
_RECORD_BYTES = {4: 76, 6: 108, 8: 140}


def _checked_values(values: np.ndarray, *, block_aligned: bool = False) -> tuple[int, np.ndarray]:
    if (not isinstance(values, np.ndarray) or values.dtype != np.float16 or
            values.ndim != 4 or values.shape[1:] != (_SIDES, _HEADS, _WIDTH)):
        raise ValueError("values must be float16 [rows, 2, 8, 128]")
    rows = int(values.shape[0])
    if rows < 1 or (block_aligned and rows % _BLOCK_ROWS != 0):
        suffix = " and divisible by 32" if block_aligned else ""
        raise ValueError(f"rows must be positive{suffix}")
    if not np.isfinite(values).all():
        raise ValueError("values must contain finite FP16 values")
    return rows, np.ascontiguousarray(values).reshape(-1, _WIDTH)


def _precision(bits: int) -> int:
    if isinstance(bits, (bool, np.bool_)) or not isinstance(bits, (int, np.integer)) or int(bits) not in _LUTS:
        raise ValueError("bits must be 4, 6, or 8")
    return int(bits)


def _quantize(source: np.ndarray, mean: np.ndarray, scale: np.ndarray, bits: int) -> np.ndarray:
    """Quantize normalized values to retained high QBit code prefixes."""
    mean32 = np.asarray(mean, dtype=np.float32)
    scale32 = np.asarray(scale, dtype=np.float32)
    centered = source - mean32[:, None]
    normalized = np.divide(
        np.abs(centered), scale32[:, None], out=np.zeros_like(centered),
        where=scale32[:, None] != 0,
    )
    positive = np.searchsorted(_POSITIVE_BOUNDARIES, normalized, side="left").clip(0, 127)
    prefix = positive >> (8 - bits)
    return np.where(centered < 0, (1 << bits) - 1 - prefix, prefix).astype(np.uint8)


def _decode_vectors(codes: np.ndarray, moments: np.ndarray, bits: int) -> np.ndarray:
    mean = moments[:, 0].astype(np.float32)[:, None]
    scale = moments[:, 1].astype(np.float32)[:, None]
    product = np.multiply(scale, _LUTS[bits][codes], dtype=np.float32)
    values = np.add(mean, product, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        return values.astype(np.float16)


def _positive_indices(source: np.ndarray, mean: np.ndarray, scales: np.ndarray) -> np.ndarray:
    mean32 = mean.astype(np.float32)
    scale32 = scales.astype(np.float32)
    centered = source - mean32[:, None]
    normalized = np.divide(
        np.abs(centered[:, None, :]), scale32[:, :, None],
        out=np.zeros((len(source), scales.shape[1], _WIDTH), dtype=np.float32),
        where=scale32[:, :, None] != 0,
    )
    return np.searchsorted(_POSITIVE_BOUNDARIES, normalized, side="left").clip(0, 127).astype(np.uint8)


def _scale_scores(source: np.ndarray, mean: np.ndarray, scales: np.ndarray,
                  bits: int, positive: np.ndarray | None = None) -> np.ndarray:
    """Score candidate scales after separate FP32 ops and an FP16 store.

    The two largest squared errors are omitted because those channels are
    restored exactly in every record.
    """
    mean32 = mean.astype(np.float32)
    scale32 = scales.astype(np.float32)
    centered = source - mean32[:, None]
    if positive is None:
        positive = _positive_indices(source, mean, scales)
    prefix = positive >> (8 - bits)
    codes = np.where(centered[:, None, :] < 0, (1 << bits) - 1 - prefix, prefix).astype(np.uint8)
    product = np.multiply(scale32[:, :, None], _LUTS[bits][codes], dtype=np.float32)
    values = np.add(mean32[:, None, None], product, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        decoded = values.astype(np.float16).astype(np.float32)
    squared = np.square(source[:, None, :] - decoded, dtype=np.float32)
    retained = np.partition(squared, _WIDTH - 2, axis=2)[:, :, :_WIDTH - 2]
    return retained.sum(axis=2, dtype=np.float64)


def _candidate_scales(std64: np.ndarray, multipliers: np.ndarray) -> np.ndarray:
    scale = std64[:, None] * (multipliers if multipliers.ndim == 2 else multipliers[None, :])
    raw = np.minimum(scale, np.float64(65504.0))
    return raw.astype(np.float16)


def _fit_scales(source: np.ndarray, mean: np.ndarray, std64: np.ndarray,
                bits: int, search: str, scales: np.ndarray | None = None,
                positive: np.ndarray | None = None) -> np.ndarray:
    grid = _FAST_SCALE_GRID if search == "fast" else _FULL_SCALE_GRID
    if scales is None:
        scales = _candidate_scales(std64, grid)
    if positive is None:
        positive = _positive_indices(source, mean, scales)
    scores = _scale_scores(source, mean, scales, bits, positive)
    best_index = np.argmin(scores, axis=1)
    best_scores = scores[np.arange(len(source)), best_index]
    best_scale = scales[np.arange(len(source)), best_index].copy()

    if search == "full":
        best_multiplier = grid[best_index]
        refine = np.minimum(best_multiplier[:, None] * _REFINE_FACTORS[None, :], np.float32(2.25))
        refined_scales = _candidate_scales(std64, refine)
        refined_scores = _scale_scores(source, mean, refined_scales, bits)
        refined_index = np.argmin(refined_scores, axis=1)
        refined_best = refined_scores[np.arange(len(source)), refined_index]
        improve = refined_best < best_scores
        best_scale[improve] = refined_scales[np.arange(len(source))[improve], refined_index[improve]]
        best_scores[improve] = refined_best[improve]

    # A zero-scale reconstruction is a finite safety fallback for extreme
    # vectors where all searched scales overflow after the FP16 store.
    best_scale[~np.isfinite(best_scores)] = np.float16(0)
    return best_scale


def fit(values: np.ndarray, *, search: str = "fast") -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fit P4, P6 and P8 vectors with two exact channels per vector.

    ``search="fast"`` uses five scale multipliers; ``search="full"`` adds a
    wider grid and a local refinement around each vector's best scale. Scores
    are measured after the FP16 reconstruction and exact top-two corrections.
    """
    _, flat = _checked_values(values)
    if search not in ("fast", "full"):
        raise ValueError("search must be 'fast' or 'full'")
    count = len(flat)
    result = {
        bits: (
            np.empty((count, _WIDTH), dtype=np.uint8),
            np.empty((count, 2), dtype=np.float16),
            np.empty((count, 2), dtype=np.uint8),
        )
        for bits in (4, 6, 8)
    }

    batch_rows = 1024
    grid = _FAST_SCALE_GRID if search == "fast" else _FULL_SCALE_GRID
    for first in range(0, count, batch_rows):
        last = min(first + batch_rows, count)
        source = flat[first:last].astype(np.float32)
        source64 = source.astype(np.float64)
        mean64 = source64.mean(axis=1)
        centered64 = source64 - mean64[:, None]
        std64 = np.sqrt(np.mean(centered64 * centered64, axis=1))
        mean = mean64.astype(np.float16)
        candidate_scales = _candidate_scales(std64, grid)
        candidate_positive = _positive_indices(source, mean, candidate_scales)
        for bits in (4, 6, 8):
            codes_out, moments_out, indices_out = result[bits]
            scale = _fit_scales(source, mean, std64, bits, search,
                                candidate_scales, candidate_positive)
            codes = _quantize(source, mean, scale, bits)
            moments = np.stack((mean, scale), axis=1).astype(np.float16)
            decoded = _decode_vectors(codes, moments, bits).astype(np.float32)
            errors = np.abs(source - decoded)
            # Stable descending sort resolves ties by channel number. The
            # stored correction list itself is canonical ascending order.
            selected = np.argsort(-errors, axis=1, kind="stable")[:, :2]
            selected.sort(axis=1)
            codes_out[first:last] = codes
            moments_out[first:last] = moments
            indices_out[first:last] = selected.astype(np.uint8)
    return result


def _checked_fit_tuple(fit_tuple: object, count: int, bits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(fit_tuple, tuple) or len(fit_tuple) != 3:
        raise ValueError("fit tuple must contain codes, moments, and indices")
    codes, moments, indices = fit_tuple
    if not isinstance(codes, np.ndarray) or codes.dtype != np.uint8 or codes.shape != (count, _WIDTH):
        raise ValueError("codes must be uint8 [rows*16, 128]")
    if np.any(codes >= (1 << bits)):
        raise ValueError("code is outside the selected precision")
    if not isinstance(moments, np.ndarray) or moments.dtype != np.float16 or moments.shape != (count, 2):
        raise ValueError("moments must be float16 [rows*16, 2]")
    if not np.isfinite(moments).all() or np.any(moments[:, 1] < 0):
        raise ValueError("moments must be finite with nonnegative scales")
    if not isinstance(indices, np.ndarray) or indices.dtype != np.uint8 or indices.shape != (count, 2):
        raise ValueError("indices must be uint8 [rows*16, 2]")
    if np.any(indices[:, 0] >= indices[:, 1]):
        raise ValueError("correction channels must be sorted and unique")
    return codes, moments, indices


def reconstruct(values: np.ndarray, fit_tuple: tuple[np.ndarray, np.ndarray, np.ndarray], bits: int) -> np.ndarray:
    """Decode a fitted stream and restore exact row zero and two channels."""
    precision = _precision(bits)
    rows, flat = _checked_values(values)
    codes, moments, indices = _checked_fit_tuple(fit_tuple, len(flat), precision)
    decoded = _decode_vectors(codes, moments, precision)
    vector_index = np.arange(len(flat))[:, None]
    decoded[vector_index, indices] = flat[vector_index, indices]
    if not np.isfinite(decoded).all():
        raise ValueError("decoded vectors are not finite FP16")
    shaped = decoded.reshape(rows, _SIDES, _HEADS, _WIDTH)
    shaped[0] = values[0]
    return shaped


def _encode_codes(codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack an array ending in 128 codes, preserving any leading dimensions."""
    if (not isinstance(codes, np.ndarray) or codes.dtype != np.uint8 or
            codes.ndim < 1 or codes.shape[-1] != _WIDTH or np.any(codes >= (1 << bits))):
        raise ValueError("codes must be uint8 with a final width of 128 and valid precision values")
    if bits == 4:
        return (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)
    if bits == 6:
        low = codes[..., 0::2] & 0x0F
        high = (codes[..., 1::2] & 0x0F) << 4
        nibbles = low | high
        upper = codes[..., 0::4] >> 4
        upper |= (codes[..., 1::4] >> 4) << 2
        upper |= (codes[..., 2::4] >> 4) << 4
        upper |= (codes[..., 3::4] >> 4) << 6
        return np.concatenate((nibbles, upper), axis=-1).astype(np.uint8)
    if bits == 8:
        return codes.copy()
    raise ValueError("bits must be 4, 6, or 8")


def _decode_codes(packed: np.ndarray, bits: int) -> np.ndarray:
    """Unpack code bytes with an arbitrary leading batch shape."""
    if not isinstance(packed, np.ndarray) or packed.dtype != np.uint8:
        raise ValueError("packed codes must be a uint8 array")
    if bits == 4:
        if packed.shape[-1] != 64:
            raise ValueError("P4 packed codes must end in 64 bytes")
        codes = np.empty(packed.shape[:-1] + (_WIDTH,), dtype=np.uint8)
        codes[..., 0::2] = packed & 0x0F
        codes[..., 1::2] = packed >> 4
        return codes
    if bits == 6:
        if packed.shape[-1] != 96:
            raise ValueError("P6 packed codes must end in 96 bytes")
        low = packed[..., :64]
        high = packed[..., 64:]
        codes = np.empty(packed.shape[:-1] + (_WIDTH,), dtype=np.uint8)
        codes[..., 0::2] = low & 0x0F
        codes[..., 1::2] = low >> 4
        for position in range(4):
            codes[..., position::4] |= ((high >> (2 * position)) & 0x03) << 4
        return codes
    if bits == 8:
        if packed.shape[-1] != _WIDTH:
            raise ValueError("P8 packed codes must end in 128 bytes")
        return packed.copy()
    raise ValueError("bits must be 4, 6, or 8")


def _entry_order(rows: int):
    for head in range(_HEADS):
        for block in range(rows // _BLOCK_ROWS):
            for side in range(_SIDES):
                yield head, block, side


def encode(values: np.ndarray, fits: Mapping[int, tuple[np.ndarray, np.ndarray, np.ndarray]], plan: np.ndarray) -> bytes:
    """Encode a slot using a P4/P6/P8 block plan.

    The low two tag bits are 0=P4, 1=P6, and 2=P8. The other bits hold the
    absolute byte offset of that block's payload in this returned byte string.
    """
    rows, flat = _checked_values(values, block_aligned=True)
    if not isinstance(fits, Mapping) or set(fits) != {4, 6, 8}:
        raise ValueError("fits must contain P4, P6, and P8 tuples")
    checked = {bits: _checked_fit_tuple(fits[bits], len(flat), bits) for bits in (4, 6, 8)}
    if not isinstance(plan, np.ndarray) or plan.dtype != np.uint8 or plan.shape != (_HEADS, rows // _BLOCK_ROWS, _SIDES):
        raise ValueError("plan must be uint8 [8, rows//32, 2]")
    if np.any((plan != 4) & (plan != 6) & (plan != 8)):
        raise ValueError("plan entries must be 4, 6, or 8")

    entries = np.asarray(list(_entry_order(rows)), dtype=np.int32)
    entry_count = len(entries)
    directory_end = _EXACT_ROW_BYTES + entry_count * 4
    kinds = ((plan.reshape(-1).astype(np.int16) - 4) // 2).astype(np.uint8)
    bits_by_kind = np.array([4, 6, 8], dtype=np.uint8)
    bits_by_entry = bits_by_kind[kinds]
    block_sizes = np.array([_BLOCK_ROWS * _RECORD_BYTES[int(bits)] for bits in bits_by_entry], dtype=np.int64)
    relative_offsets = np.concatenate((np.array([0], dtype=np.int64), np.cumsum(block_sizes[:-1])))
    absolute_offsets = directory_end + relative_offsets
    if np.any(absolute_offsets & 3):
        raise AssertionError("canonical mixed block offsets must be 4-byte aligned")
    tagged = absolute_offsets.astype(np.uint32) | kinds.astype(np.uint32)
    directory = tagged.astype("<u4", copy=False).tobytes()
    payloads = np.empty(int(block_sizes.sum()), dtype=np.uint8)
    row_index = entries[:, 1, None] * _BLOCK_ROWS + np.arange(_BLOCK_ROWS, dtype=np.int32)[None, :]
    vector_index = (row_index * _SIDES + entries[:, 2, None]) * _HEADS + entries[:, 0, None]
    source_bits = np.asarray(flat, dtype="<f2").view("<u2")

    for bits in (4, 6, 8):
        group = np.flatnonzero(bits_by_entry == bits)
        if not len(group):
            continue
        vectors = vector_index[group]
        codes_all, moments_all, indices_all = checked[bits]
        codes = codes_all[vectors]
        moments = moments_all[vectors]
        indices = indices_all[vectors]
        half_bits = source_bits[vectors[:, :, None], indices]
        corrections = indices.astype(np.uint32) | (half_bits.astype(np.uint32) << 16)
        records = np.empty((len(group), _BLOCK_ROWS, _RECORD_BYTES[bits]), dtype=np.uint8)
        records[..., :4] = np.asarray(moments, dtype="<f2").view(np.uint8).reshape(len(group), _BLOCK_ROWS, 4)
        records[..., 4:12] = corrections.astype("<u4", copy=False).view(np.uint8).reshape(len(group), _BLOCK_ROWS, 8)
        records[..., 12:] = _encode_codes(codes, bits)
        for group_index, entry_index in enumerate(group):
            start = int(relative_offsets[entry_index])
            stop = start + int(block_sizes[entry_index])
            payloads[start:stop] = records[group_index].reshape(-1)

    exact_row = np.asarray(values[0], dtype="<f2").tobytes(order="C")
    if len(exact_row) != _EXACT_ROW_BYTES:
        raise AssertionError("invalid exact row-zero byte count")
    return exact_row + directory + payloads.tobytes()


def decode(blob: bytes | bytearray | memoryview, rows: int) -> np.ndarray:
    """Validate and decode a canonical mixed slot into ``[rows, 2, 8, 128]``."""
    if isinstance(rows, (bool, np.bool_)) or not isinstance(rows, (int, np.integer)):
        raise ValueError("rows must be an integer")
    rows = int(rows)
    if rows < 1 or rows % _BLOCK_ROWS != 0:
        raise ValueError("rows must be positive and divisible by 32")
    try:
        view = memoryview(blob).cast("B")
    except (TypeError, ValueError) as exc:
        raise ValueError("blob must be a byte buffer") from exc
    entries = np.asarray(list(_entry_order(rows)), dtype=np.int32)
    directory_start = _EXACT_ROW_BYTES
    directory_end = directory_start + 4 * len(entries)
    if len(view) < directory_end:
        raise ValueError("truncated mixed slot directory")
    output = np.empty((rows, _SIDES, _HEADS, _WIDTH), dtype=np.float16)
    tagged = np.frombuffer(view, dtype="<u4", count=len(entries), offset=directory_start)
    kinds = tagged & np.uint32(3)
    if np.any(kinds == 3):
        raise ValueError("invalid mixed block kind")
    offsets = tagged & np.uint32(0xFFFFFFFC)
    block_sizes = np.array([_BLOCK_ROWS * _RECORD_BYTES[4],
                            _BLOCK_ROWS * _RECORD_BYTES[6],
                            _BLOCK_ROWS * _RECORD_BYTES[8]], dtype=np.int64)[kinds]
    expected_offsets = directory_end + np.concatenate((np.array([0], dtype=np.int64),
                                                         np.cumsum(block_sizes[:-1])))
    if not np.array_equal(offsets, expected_offsets.astype(np.uint32)):
        raise ValueError("noncanonical mixed block offset or payload order")
    total_end = directory_end + int(block_sizes.sum())
    if total_end != len(view):
        raise ValueError("mixed slot has trailing or missing bytes")

    row_index = entries[:, 1, None] * _BLOCK_ROWS + np.arange(_BLOCK_ROWS, dtype=np.int32)[None, :]
    vector_index = (row_index * _SIDES + entries[:, 2, None]) * _HEADS + entries[:, 0, None]
    output_flat = output.reshape(rows * _SIDES * _HEADS, _WIDTH)
    for bits, kind in ((4, 0), (6, 1), (8, 2)):
        group = np.flatnonzero(kinds == kind)
        if not len(group):
            continue
        record_bytes = _RECORD_BYTES[bits]
        block_bytes = _BLOCK_ROWS * record_bytes
        blocks = np.empty((len(group), _BLOCK_ROWS, record_bytes), dtype=np.uint8)
        for group_index, entry_index in enumerate(group):
            offset = int(offsets[entry_index])
            blocks[group_index] = np.frombuffer(view, dtype=np.uint8, count=block_bytes,
                                                offset=offset).reshape(_BLOCK_ROWS, record_bytes)
        records = blocks.reshape(-1, record_bytes)
        moments = records[:, :4].copy().view("<f2").reshape(-1, 2).astype(np.float16)
        if not np.isfinite(moments).all() or np.any(moments[:, 1] < 0):
            raise ValueError("invalid mixed record moments")
        corrections = records[:, 4:12].copy().view("<u4").reshape(-1, 2)
        channels = corrections & np.uint32(0xFF)
        reserved = (corrections >> np.uint32(8)) & np.uint32(0xFF)
        half_bits = corrections >> np.uint32(16)
        if (np.any(channels >= _WIDTH) or np.any(reserved != 0) or
                np.any(channels[:, 0] >= channels[:, 1])):
            raise ValueError("invalid mixed record correction list")
        exact = half_bits.astype("<u2").view("<f2").astype(np.float16)
        if not np.isfinite(exact).all():
            raise ValueError("nonfinite mixed record correction")
        code_bytes = records[:, 12:]
        codes = _decode_codes(code_bytes, bits)
        decoded = _decode_vectors(codes, moments, bits)
        vector_rows = vector_index[group].reshape(-1)
        vector_ids = np.arange(len(vector_rows))
        decoded[vector_ids[:, None], channels] = exact
        if not np.isfinite(decoded).all():
            raise ValueError("decoded mixed record is not finite FP16")
        output_flat[vector_rows] = decoded

    row_zero = np.frombuffer(view[:_EXACT_ROW_BYTES], dtype="<f2").astype(np.float16)
    if not np.isfinite(row_zero).all():
        raise ValueError("exact row zero contains nonfinite FP16 values")
    output[0] = row_zero.reshape(_SIDES, _HEADS, _WIDTH)
    return output

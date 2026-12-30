"""Pack mixed Dory2 V vectors for the offline cross-loop delta experiment.

The payload has a 16-byte header, a 2-bit mode for each row/head vector, one
little-endian 32-bit body offset per 32 vectors, and the selected records.
Each P8 vector costs 144 bytes, P4 costs ``72 + 3*n`` bytes, and FP16 costs
256 bytes. Thus ``packed_size`` is exactly

    16 + ceil(vectors / 4) + 4 * ceil(vectors / 32)
      + 144 * p8 + (72 + 3*n) * p4 + 256 * fp16.

P4 records contain a Gaussian-coded target-minus-donor residual. Unpacking
adds that residual to the supplied decoded P8 donor and rounds to FP16 before
applying any exact-original channel overrides. LUT bits are copied from the
repository's canonical Crystal Gaussian codec and need no runtime dependency.
"""

from __future__ import annotations

import struct

import numpy as np


_MAGIC = b"DVK1"
_HEADER = struct.Struct("<4sIIB3s")
_HEADER_BYTES = _HEADER.size
_PAGE_VECTORS = 32
_MAX_EXCEPTIONS = 24
_P8_BYTES = 144
_P4_BYTES = 72
_FP16_BYTES = 256

# Exact Float32 bit patterns generated with QwenQBitGaussianCodec from
# src/ml/models/qwen35/qbit/gaussian_codec.cr. P8's full-code table is the
# BF16-rounded positive half followed by exact negative reflection.
_P8_POSITIVE_BITS = np.array(
    [
        0x3BA10000, 0x3C720000, 0x3CCA0000, 0x3D0D0000, 0x3D350000, 0x3D5E0000, 0x3D830000, 0x3D970000,
        0x3DAB0000, 0x3DC00000, 0x3DD40000, 0x3DE80000, 0x3DFD0000, 0x3E080000, 0x3E130000, 0x3E1D0000,
        0x3E270000, 0x3E310000, 0x3E3B0000, 0x3E460000, 0x3E500000, 0x3E5A0000, 0x3E650000, 0x3E6F0000,
        0x3E790000, 0x3E820000, 0x3E870000, 0x3E8C0000, 0x3E920000, 0x3E970000, 0x3E9C0000, 0x3EA10000,
        0x3EA70000, 0x3EAC0000, 0x3EB10000, 0x3EB70000, 0x3EBC0000, 0x3EC20000, 0x3EC70000, 0x3ECC0000,
        0x3ED20000, 0x3ED70000, 0x3EDD0000, 0x3EE20000, 0x3EE80000, 0x3EEE0000, 0x3EF30000, 0x3EF90000,
        0x3EFF0000, 0x3F020000, 0x3F050000, 0x3F080000, 0x3F0B0000, 0x3F0E0000, 0x3F110000, 0x3F140000,
        0x3F170000, 0x3F1A0000, 0x3F1D0000, 0x3F200000, 0x3F230000, 0x3F260000, 0x3F290000, 0x3F2C0000,
        0x3F300000, 0x3F330000, 0x3F360000, 0x3F390000, 0x3F3D0000, 0x3F400000, 0x3F430000, 0x3F470000,
        0x3F4A0000, 0x3F4E0000, 0x3F510000, 0x3F550000, 0x3F590000, 0x3F5C0000, 0x3F600000, 0x3F640000,
        0x3F680000, 0x3F6C0000, 0x3F700000, 0x3F740000, 0x3F780000, 0x3F7C0000, 0x3F800000, 0x3F820000,
        0x3F840000, 0x3F870000, 0x3F890000, 0x3F8B0000, 0x3F8E0000, 0x3F900000, 0x3F930000, 0x3F960000,
        0x3F980000, 0x3F9B0000, 0x3F9E0000, 0x3FA10000, 0x3FA40000, 0x3FA80000, 0x3FAB0000, 0x3FAF0000,
        0x3FB30000, 0x3FB70000, 0x3FBC0000, 0x3FC00000, 0x3FC50000, 0x3FCB0000, 0x3FD10000, 0x3FD70000,
        0x3FDD0000, 0x3FE50000, 0x3FEC0000, 0x3FF50000, 0x3FFE0000, 0x40040000, 0x40090000, 0x400F0000,
        0x40160000, 0x401E0000, 0x40260000, 0x40300000, 0x403C0000, 0x404A0000, 0x405E0000, 0x407C0000,
    ],
    dtype="<u4",
).view("<f4")
_P8_LUT = np.concatenate((_P8_POSITIVE_BITS, -_P8_POSITIVE_BITS[::-1])).astype(np.float32)

# Exact ClickHouse QBit P4 prefix-centroid Float32 bits from the same canonical
# Crystal codec, indexed by the retained 4-bit prefix.
_P4_POSITIVE_BITS = np.array(
    [0x3DA18FB8, 0x3E747262, 0x3ECF6CEA, 0x3F158A3A,
     0x3F491A06, 0x3F8408FB, 0x3FB45DCF, 0x4007469A],
    dtype="<u4",
).view("<f4")
_P4_LUT = np.concatenate((_P4_POSITIVE_BITS, -_P4_POSITIVE_BITS[::-1])).astype(np.float32)


def _checked_modes(modes: np.ndarray) -> np.ndarray:
    if not isinstance(modes, np.ndarray) or modes.ndim != 2 or modes.dtype != np.uint8:
        raise ValueError("modes must be a uint8 [rows, heads] array")
    if modes.shape[0] < 1 or modes.shape[1] < 1 or np.any(modes > 2):
        raise ValueError("modes must contain only P8, P4, or FP16 values")
    return modes


def _checked_exception_count(n: int) -> int:
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or not 0 <= int(n) <= _MAX_EXCEPTIONS:
        raise ValueError("n must be an integer from 0 through 24")
    return int(n)


def _entry_bytes(mode: int, n: int) -> int:
    if mode == 0:
        return _P8_BYTES
    if mode == 1:
        return _P4_BYTES + 3 * n
    if mode == 2:
        return _FP16_BYTES
    raise ValueError("invalid vector mode")


def packed_size(modes: np.ndarray, n: int) -> int:
    """Return exact payload bytes for a mode map and fixed P4 override count."""
    modes = _checked_modes(modes)
    n = _checked_exception_count(n)
    vectors = int(modes.size)
    counts = np.bincount(modes.reshape(-1), minlength=3)
    pages = (vectors + _PAGE_VECTORS - 1) // _PAGE_VECTORS
    return (
        _HEADER_BYTES
        + (vectors + 3) // 4
        + 4 * pages
        + _P8_BYTES * int(counts[0])
        + (_P4_BYTES + 3 * n) * int(counts[1])
        + _FP16_BYTES * int(counts[2])
    )


def _source_arrays(p8, p4, original, modes, indices):
    modes = _checked_modes(modes)
    rows, heads = modes.shape
    if not isinstance(p8, np.ndarray) or p8.dtype != np.uint8 or p8.shape != (rows, heads, _P8_BYTES):
        raise ValueError("p8 must be uint8 [rows, heads, 144]")
    if not isinstance(p4, np.ndarray) or p4.dtype != np.uint8 or p4.shape != (rows, heads, _P4_BYTES):
        raise ValueError("p4 must be uint8 [rows, heads, 72]")
    if not isinstance(original, np.ndarray) or original.dtype != np.float16 or original.shape != (rows, heads, 128):
        raise ValueError("original must be float16 [rows, heads, 128]")
    if not np.isfinite(original).all():
        raise ValueError("original must contain finite FP16 values")
    if not isinstance(indices, np.ndarray) or indices.ndim != 3 or indices.shape[:2] != (rows, heads):
        raise ValueError("indices must be integer [rows, heads, n]")
    if not np.issubdtype(indices.dtype, np.integer) or np.issubdtype(indices.dtype, np.bool_):
        raise ValueError("indices must have an integer dtype")
    n = _checked_exception_count(indices.shape[2])
    return (
        np.ascontiguousarray(p8).reshape(-1, _P8_BYTES),
        np.ascontiguousarray(p4).reshape(-1, _P4_BYTES),
        np.ascontiguousarray(original, dtype="<f2").reshape(-1, 128),
        modes.reshape(-1),
        np.ascontiguousarray(indices).reshape(rows * heads, n),
        n,
    )


def pack(
    p8: np.ndarray,
    p4: np.ndarray,
    original: np.ndarray,
    modes: np.ndarray,
    indices: np.ndarray,
) -> bytes:
    """Pack selected P8, corrected-delta P4, or exact FP16 V vectors.

    ``indices`` has one fixed-width exception list per vector. Its values are
    read only when that vector selects P4; each selected list must contain
    unique channel IDs in 0..127. Each P4 override stores ``channel:u8`` and
    the original channel's little-endian FP16 bits, for three bytes total.
    """
    p8_rows, p4_rows, original_rows, flat_modes, flat_indices, n = _source_arrays(
        p8, p4, original, modes, indices
    )
    rows, heads = modes.shape
    vectors = flat_modes.size
    mode_map = bytearray((vectors + 3) // 4)
    for index, mode in enumerate(flat_modes):
        mode_map[index // 4] |= int(mode) << ((index % 4) * 2)

    body = bytearray()
    page_offsets = []
    for index, mode_value in enumerate(flat_modes):
        if index % _PAGE_VECTORS == 0:
            if len(body) > 0xFFFFFFFF:
                raise ValueError("payload body exceeds 32-bit page offsets")
            page_offsets.append(len(body))
        mode = int(mode_value)
        if mode == 0:
            body.extend(p8_rows[index].tobytes())
        elif mode == 1:
            channels = flat_indices[index]
            if np.any(channels < 0) or np.any(channels >= 128) or np.unique(channels).size != n:
                raise ValueError("selected P4 exception channels must be unique IDs in 0..127")
            body.extend(p4_rows[index].tobytes())
            for channel_value in channels:
                channel = int(channel_value)
                half_bits = int(original_rows[index, channel].view("<u2"))
                body.append(channel)
                body.extend(half_bits.to_bytes(2, "little"))
        else:
            body.extend(original_rows[index].tobytes())

    if len(body) > 0xFFFFFFFF:
        raise ValueError("payload body exceeds 32-bit page offsets")
    header = _HEADER.pack(_MAGIC, rows, heads, n, b"\0\0\0")
    offsets = struct.pack(f"<{len(page_offsets)}I", *page_offsets)
    payload = header + bytes(mode_map) + offsets + bytes(body)
    expected = packed_size(modes, n)
    if len(payload) != expected:
        raise AssertionError("internal packed-size mismatch")
    return payload


def _read_finite_moments(record: memoryview, offset: int) -> tuple[np.float32, np.float32]:
    try:
        mean_value, sigma_value = struct.unpack_from("<ff", record, offset)
    except struct.error as exc:
        raise ValueError("truncated vector record") from exc
    mean, sigma = np.float32(mean_value), np.float32(sigma_value)
    if not np.isfinite(mean) or not np.isfinite(sigma) or sigma < 0:
        raise ValueError("invalid vector moments")
    return mean, sigma


def _as_half(values: np.ndarray) -> np.ndarray:
    if not np.isfinite(values).all() or np.any(np.abs(values) >= np.float32(65520.0)):
        raise ValueError("vector reconstruction is not finite FP16")
    return np.asarray(values, dtype="<f2").copy()


def _decode_p8(record: memoryview) -> np.ndarray:
    mean, sigma = _read_finite_moments(record, 128)
    codes = np.frombuffer(record[:128], dtype=np.uint8)
    scaled = np.multiply(sigma, _P8_LUT[codes], dtype=np.float32)
    values = np.add(mean, scaled, dtype=np.float32)
    decoded = _as_half(values)

    tails = []
    saw_empty = False
    for channel_value in record[136:140]:
        channel = int(channel_value)
        if channel == 255:
            saw_empty = True
            continue
        if saw_empty or channel >= 128 or (tails and tails[-1] >= channel):
            raise ValueError("invalid P8 exception list")
        tails.append(channel)
    for slot, channel in enumerate(tails):
        bits = int(record[channel]) | (int(record[140 + slot]) << 8)
        half = np.array([bits], dtype="<u2").view("<f2")[0]
        if not np.isfinite(half):
            raise ValueError("nonfinite P8 exception")
        decoded[channel] = half
    return decoded


def _decode_p4(record: memoryview, donor: np.ndarray, n: int) -> np.ndarray:
    mean, sigma = _read_finite_moments(record, 0)
    channels = np.arange(128, dtype=np.int16)
    bit_indices = 127 - (channels ^ 7)
    byte_indices = bit_indices >> 3
    masks = (1 << (bit_indices & 7)).astype(np.uint8)
    prefixes = np.zeros(128, dtype=np.uint8)
    for plane in range(4):
        plane_bytes = np.frombuffer(record, dtype=np.uint8, count=16, offset=8 + plane * 16)
        present = (plane_bytes[byte_indices] & masks) != 0
        prefixes |= present.astype(np.uint8) << (3 - plane)

    residual = np.add(mean, np.multiply(sigma, _P4_LUT[prefixes], dtype=np.float32), dtype=np.float32)
    corrected = np.add(np.asarray(donor, dtype=np.float32), residual, dtype=np.float32)
    decoded = _as_half(corrected)

    seen = set()
    for slot in range(n):
        offset = _P4_BYTES + slot * 3
        channel = int(record[offset])
        if channel >= 128 or channel in seen:
            raise ValueError("invalid P4 exception list")
        seen.add(channel)
        bits = int(record[offset + 1]) | (int(record[offset + 2]) << 8)
        half = np.array([bits], dtype="<u2").view("<f2")[0]
        if not np.isfinite(half):
            raise ValueError("nonfinite P4 exception")
        decoded[channel] = half
    return decoded


def _payload_layout(view: memoryview, donor: np.ndarray):
    if len(view) < _HEADER_BYTES:
        raise ValueError("truncated payload header")
    magic, rows, heads, n, reserved = _HEADER.unpack_from(view)
    if magic != _MAGIC or reserved != b"\0\0\0" or n > _MAX_EXCEPTIONS or rows == 0 or heads == 0:
        raise ValueError("invalid payload header")
    if not isinstance(donor, np.ndarray) or donor.dtype != np.float16 or donor.shape != (rows, heads, 128):
        raise ValueError("donor must be float16 [rows, heads, 128] with matching shape")
    if not np.isfinite(donor).all():
        raise ValueError("donor must contain finite FP16 values")

    vectors = rows * heads
    map_bytes = (vectors + 3) // 4
    pages = (vectors + _PAGE_VECTORS - 1) // _PAGE_VECTORS
    body_start = _HEADER_BYTES + map_bytes + 4 * pages
    if body_start > len(view):
        raise ValueError("truncated mode map or page table")
    mode_bytes = view[_HEADER_BYTES:_HEADER_BYTES + map_bytes]
    modes = np.empty(vectors, dtype=np.uint8)
    for index in range(vectors):
        modes[index] = (mode_bytes[index // 4] >> ((index % 4) * 2)) & 3
    if np.any(modes > 2):
        raise ValueError("invalid mode in payload")
    used_mode_bits = (vectors % 4) * 2
    if used_mode_bits and (mode_bytes[-1] >> used_mode_bits):
        raise ValueError("nonzero mode-map padding")

    offsets = struct.unpack_from(f"<{pages}I", view, _HEADER_BYTES + map_bytes)
    counts = np.bincount(modes, minlength=3)
    body_bytes = (
        _P8_BYTES * int(counts[0])
        + (_P4_BYTES + 3 * n) * int(counts[1])
        + _FP16_BYTES * int(counts[2])
    )
    if body_start + body_bytes != len(view):
        raise ValueError("payload length does not match mode map")

    expected_offset = 0
    for index, mode_value in enumerate(modes):
        if index % _PAGE_VECTORS == 0:
            page = index // _PAGE_VECTORS
            if offsets[page] != expected_offset:
                raise ValueError("invalid page offset")
        expected_offset += _entry_bytes(int(mode_value), n)
    if expected_offset != body_bytes:
        raise ValueError("invalid payload body extent")
    return rows, heads, n, modes, offsets, body_start


def unpack(payload: bytes, donor: np.ndarray) -> np.ndarray:
    """Reconstruct a ``float16 [rows, heads, 128]`` mixed V array."""
    try:
        view = memoryview(payload).cast("B")
    except (TypeError, ValueError) as exc:
        raise ValueError("payload must be a contiguous bytes-like object") from exc
    rows, heads, n, modes, page_offsets, body_start = _payload_layout(view, donor)
    result = np.empty((rows, heads, 128), dtype=np.float16)
    vectors = rows * heads
    for page, page_start in enumerate(range(0, vectors, _PAGE_VECTORS)):
        cursor = int(page_offsets[page])
        page_end = min(page_start + _PAGE_VECTORS, vectors)
        for index in range(page_start, page_end):
            mode = int(modes[index])
            row, head = divmod(index, heads)
            size = _entry_bytes(mode, n)
            record = view[body_start + cursor:body_start + cursor + size]
            if len(record) != size:
                raise ValueError("truncated vector entry")
            if mode == 0:
                decoded = _decode_p8(record)
            elif mode == 1:
                decoded = _decode_p4(record, donor[row, head], n)
            else:
                decoded = np.frombuffer(record, dtype="<f2", count=128).copy()
                if not np.isfinite(decoded).all():
                    raise ValueError("nonfinite FP16 vector")
            result[row, head] = decoded
            cursor += size
    return result

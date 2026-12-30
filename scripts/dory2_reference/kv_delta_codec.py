"""Canonical paged codec for mixed Dory2 V vectors.

K remains in its independent stream. Each V vector is P8, a Gaussian P4
residual plus up to eight exact channel corrections, or exact FP16. The page
directory and descriptors are deliberately self-contained so a decoder can
locate a record without scanning records from earlier pages.
"""

from __future__ import annotations

import struct

import numpy as np

from kv_value_codec import _P4_LUT, _P8_LUT, _as_half, _read_finite_moments


_HEADER = struct.Struct("<4sIII")
_MAGIC = b"DVV2"
_PAGE_VECTORS = 64
_HEADS = 8
_CHANNELS = 128
_P8_BYTES = 144
_P4_BYTES = 72
_EXACT_BYTES = 256
_MAX_PATCHES = 8
_P8_TAG = 15
_EXACT_TAG = 14


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) & -alignment


def _checked_modes(modes: np.ndarray) -> np.ndarray:
    if not isinstance(modes, np.ndarray) or modes.dtype != np.uint8 or modes.ndim != 2:
        raise ValueError("modes must be a uint8 [rows, 8] array")
    if modes.shape[0] < 1 or modes.shape[1] != _HEADS or np.any(modes > 2):
        raise ValueError("modes must contain rows of eight P8, delta, or exact values")
    return modes


def _checked_counts(modes: np.ndarray, counts: np.ndarray) -> np.ndarray:
    if (not isinstance(counts, np.ndarray) or counts.dtype != np.uint8
            or counts.shape != modes.shape):
        raise ValueError("counts must be a uint8 array with the same [rows, 8] shape as modes")
    if np.any(counts > _MAX_PATCHES) or np.any((modes != 1) & (counts != 0)):
        raise ValueError("counts must be 0 through 8 and nonzero only for delta vectors")
    return counts


def _p4_record_bytes(count: int) -> int:
    return _align(_P4_BYTES + 3 * count, 4)


def packed_size(modes: np.ndarray, counts: np.ndarray) -> int:
    """Return the exact byte count for a mode and per-vector patch map."""
    modes = _checked_modes(modes)
    counts = _checked_counts(modes, counts)
    vectors = int(modes.size)
    pages = (vectors + _PAGE_VECTORS - 1) // _PAGE_VECTORS
    prefix_end = _HEADER.size + 4 * pages + 2 * vectors
    total = _align(prefix_end, 16)
    flat_modes = modes.reshape(-1)
    flat_counts = counts.reshape(-1)
    for first in range(0, vectors, _PAGE_VECTORS):
        last = min(first + _PAGE_VECTORS, vectors)
        page_modes = flat_modes[first:last]
        page_counts = flat_counts[first:last]
        used = _P8_BYTES * int(np.count_nonzero(page_modes == 0))
        used += _EXACT_BYTES * int(np.count_nonzero(page_modes == 2))
        delta_counts = page_counts[page_modes == 1]
        if delta_counts.size:
            used += sum(_p4_record_bytes(int(n)) for n in delta_counts)
        total += _align(used, 16)
    return total


def _checked_inputs(p8, p4, original, modes, indices, counts):
    modes = _checked_modes(modes)
    counts = _checked_counts(modes, counts)
    rows = modes.shape[0]
    if not isinstance(p8, np.ndarray) or p8.dtype != np.uint8 or p8.shape != (rows, _HEADS, _P8_BYTES):
        raise ValueError("p8 must be uint8 [rows, 8, 144]")
    if not isinstance(p4, np.ndarray) or p4.dtype != np.uint8 or p4.shape != (rows, _HEADS, _P4_BYTES):
        raise ValueError("p4 must be uint8 [rows, 8, 72]")
    if (not isinstance(original, np.ndarray) or original.dtype != np.float16
            or original.shape != (rows, _HEADS, _CHANNELS)):
        raise ValueError("original must be float16 [rows, 8, 128]")
    if not np.isfinite(original).all():
        raise ValueError("original must contain finite FP16 values")
    if (not isinstance(indices, np.ndarray) or indices.dtype != np.uint8
            or indices.shape != (rows, _HEADS, _MAX_PATCHES)):
        raise ValueError("indices must be uint8 [rows, 8, 8]")

    flat_modes = modes.reshape(-1)
    flat_counts = counts.reshape(-1)
    flat_p4 = np.ascontiguousarray(p4).reshape(-1, _P4_BYTES)
    flat_indices = np.ascontiguousarray(indices).reshape(-1, _MAX_PATCHES)
    flat_original = np.ascontiguousarray(original, dtype="<f2").reshape(-1, _CHANNELS)
    flat_bits = flat_original.view("<u2")

    delta_ids = np.flatnonzero(flat_modes == 1)
    if delta_ids.size:
        moments = np.ascontiguousarray(flat_p4[delta_ids, :8]).view("<f4").reshape(-1, 2)
        if not np.isfinite(moments).all() or np.any(moments[:, 1] < 0):
            raise ValueError("selected P4 residual moments must be finite with nonnegative sigma")
        for vector in delta_ids:
            count = int(flat_counts[vector])
            channels = flat_indices[vector, :count]
            if np.any(channels >= _CHANNELS) or np.unique(channels).size != count:
                raise ValueError("selected delta patch channels must be unique IDs in 0..127")

    return (np.ascontiguousarray(p8).reshape(-1, _P8_BYTES), flat_p4,
            flat_original, flat_bits, flat_modes, flat_counts, flat_indices)


def _repack_p4_nibbles(native: np.ndarray) -> np.ndarray:
    """Convert native four transposed bitplanes to channel-paired nibbles."""
    channels = np.arange(_CHANNELS, dtype=np.int16)
    bit_indices = 127 - (channels ^ 7)
    byte_indices = bit_indices >> 3
    masks = (1 << (bit_indices & 7)).astype(np.uint8)
    prefixes = np.zeros((len(native), _CHANNELS), dtype=np.uint8)
    for plane in range(4):
        plane_bytes = native[:, 8 + plane * 16:8 + (plane + 1) * 16]
        present = (plane_bytes[:, byte_indices] & masks[None, :]) != 0
        prefixes |= present.astype(np.uint8) << (3 - plane)
    return prefixes[:, 0::2] | (prefixes[:, 1::2] << 4)


def pack(p8, p4, original, modes, indices, counts) -> bytes:
    """Pack ``[rows, 8]`` modes into the canonical DVV2 byte stream.

    Delta patch channels are read from ``indices[row, head, :counts]`` only
    when the corresponding mode is 1. Their entries preserve input order and
    contain ``channel:u8`` followed by the original FP16 bits in little endian.
    """
    (flat_p8, flat_p4, flat_original, flat_bits, flat_modes, flat_counts,
     flat_indices) = _checked_inputs(p8, p4, original, modes, indices, counts)
    vectors = int(flat_modes.size)
    pages = (vectors + _PAGE_VECTORS - 1) // _PAGE_VECTORS
    if vectors > 0xFFFFFFFF:
        raise ValueError("vector count exceeds the DVV2 header")

    # Compute nibble form once; P4 records remain in stable vector order below.
    p4_nibbles = _repack_p4_nibbles(flat_p4)
    descriptors = [0] * vectors
    page_payloads: list[bytes] = []
    page_offsets: list[int] = []
    prefix_end = _HEADER.size + 4 * pages + 2 * vectors
    page_base = _align(prefix_end, 16)

    absolute_page = page_base
    for first in range(0, vectors, _PAGE_VECTORS):
        last = min(first + _PAGE_VECTORS, vectors)
        page = bytearray()
        for mode in (0, 2, 1):
            for vector in range(first, last):
                if int(flat_modes[vector]) != mode:
                    continue
                if len(page) % 4:
                    raise AssertionError("unaligned canonical page record")
                offset_words = len(page) // 4
                if offset_words > 0x0FFF:
                    raise ValueError("record offset does not fit the 12-bit descriptor")
                if mode == 0:
                    record_tag = _P8_TAG
                    page.extend(flat_p8[vector].tobytes())
                elif mode == 2:
                    record_tag = _EXACT_TAG
                    page.extend(flat_original[vector].tobytes())
                else:
                    count = int(flat_counts[vector])
                    record_tag = count
                    page.extend(flat_p4[vector, :8])
                    page.extend(p4_nibbles[vector].tobytes())
                    for channel_value in flat_indices[vector, :count]:
                        channel = int(channel_value)
                        page.append(channel)
                        page.extend(int(flat_bits[vector, channel]).to_bytes(2, "little"))
                    page.extend(b"\0" * (_p4_record_bytes(count) - _P4_BYTES - 3 * count))
                descriptors[vector] = (record_tag << 12) | offset_words

        page.extend(b"\0" * (_align(len(page), 16) - len(page)))
        page_bytes = bytes(page)
        if absolute_page > 0xFFFFFFFF:
            raise ValueError("page offset exceeds the DVV2 directory")
        page_offsets.append(absolute_page)
        page_payloads.append(page_bytes)
        absolute_page += len(page_bytes)

    prefix = bytearray(_HEADER.pack(_MAGIC, vectors, _PAGE_VECTORS, 0))
    prefix.extend(struct.pack(f"<{pages}I", *page_offsets))
    prefix.extend(struct.pack(f"<{vectors}H", *descriptors))
    prefix.extend(b"\0" * (page_base - len(prefix)))
    for page in page_payloads:
        prefix.extend(page)
    payload = bytes(prefix)
    if len(payload) != packed_size(modes, counts):
        raise AssertionError("internal DVV2 packed-size mismatch")
    return payload


def _decode_delta(record: memoryview, donor: np.ndarray, count: int) -> np.ndarray:
    mean, sigma = _read_finite_moments(record, 0)
    nibble_bytes = np.frombuffer(record, dtype=np.uint8, count=64, offset=8)
    prefixes = np.empty(_CHANNELS, dtype=np.uint8)
    prefixes[0::2] = nibble_bytes & 0x0F
    prefixes[1::2] = nibble_bytes >> 4
    residual = np.add(mean, np.multiply(sigma, _P4_LUT[prefixes], dtype=np.float32), dtype=np.float32)
    decoded = _as_half(np.add(np.asarray(donor, dtype=np.float32), residual, dtype=np.float32))

    seen = set()
    for slot in range(count):
        offset = _P4_BYTES + 3 * slot
        channel = int(record[offset])
        if channel >= _CHANNELS or channel in seen:
            raise ValueError("invalid delta patch channel list")
        seen.add(channel)
        bits = int(record[offset + 1]) | (int(record[offset + 2]) << 8)
        half = np.array([bits], dtype="<u2").view("<f2")[0]
        if not np.isfinite(half):
            raise ValueError("nonfinite exact delta patch")
        decoded[channel] = half
    pad_start = _P4_BYTES + 3 * count
    if any(record[pad_start:]):
        raise ValueError("nonzero delta-record padding")
    return decoded


def _decode_p8_batch(records: np.ndarray) -> np.ndarray:
    """Decode P8 records together to avoid Python overhead on real captures."""
    count = len(records)
    moments = np.ascontiguousarray(records[:, 128:136]).view("<f4").reshape(count, 2)
    means, sigmas = moments[:, 0], moments[:, 1]
    if not np.isfinite(moments).all() or np.any(sigmas < 0):
        raise ValueError("invalid P8 vector moments")
    codes = records[:, :128]
    values = means[:, None] + sigmas[:, None] * _P8_LUT[codes]
    decoded = _as_half(values)

    tails = records[:, 136:140]
    nonempty = tails != 255
    if np.any(nonempty[:, 1:] & ~nonempty[:, :-1]):
        raise ValueError("invalid P8 exception list")
    if np.any(nonempty & (tails >= 128)):
        raise ValueError("invalid P8 exception list")
    for slot in range(1, 4):
        both = nonempty[:, slot] & nonempty[:, slot - 1]
        if np.any(both & (tails[:, slot - 1] >= tails[:, slot])):
            raise ValueError("invalid P8 exception list")

    row_ids = np.arange(count)
    for slot in range(4):
        present = nonempty[:, slot]
        if not np.any(present):
            continue
        selected_rows = row_ids[present]
        channels = tails[present, slot].astype(np.intp)
        bits = records[selected_rows, channels].astype(np.uint16)
        bits |= records[present, 140 + slot].astype(np.uint16) << 8
        halves = bits.astype("<u2", copy=False).view("<f2")
        if not np.isfinite(halves).all():
            raise ValueError("nonfinite P8 exception")
        decoded[selected_rows, channels] = halves
    return decoded


def _parse_payload(payload, donor):
    try:
        view = memoryview(payload).cast("B")
    except (TypeError, ValueError) as exc:
        raise ValueError("payload must be a contiguous bytes-like object") from exc
    if len(view) < _HEADER.size:
        raise ValueError("truncated DVV2 header")
    magic, vectors, page_vectors, reserved = _HEADER.unpack_from(view)
    if (magic != _MAGIC or vectors == 0 or vectors % _HEADS or page_vectors != _PAGE_VECTORS
            or reserved != 0):
        raise ValueError("invalid DVV2 header")
    rows = vectors // _HEADS
    if (not isinstance(donor, np.ndarray) or donor.dtype != np.float16
            or donor.shape != (rows, _HEADS, _CHANNELS)):
        raise ValueError("donor must be float16 [rows, 8, 128] with matching shape")
    if not np.isfinite(donor).all():
        raise ValueError("donor must contain finite FP16 values")

    pages = (vectors + _PAGE_VECTORS - 1) // _PAGE_VECTORS
    offsets_start = _HEADER.size
    descriptors_start = offsets_start + 4 * pages
    descriptors_end = descriptors_start + 2 * vectors
    first_page = _align(descriptors_end, 16)
    if first_page > len(view):
        raise ValueError("truncated DVV2 directory")
    if any(view[descriptors_end:first_page]):
        raise ValueError("nonzero prefix padding")
    page_offsets = struct.unpack_from(f"<{pages}I", view, offsets_start)
    descriptors = struct.unpack_from(f"<{vectors}H", view, descriptors_start)

    decoded_modes = np.empty(vectors, dtype=np.uint8)
    patch_counts = np.zeros(vectors, dtype=np.uint8)
    record_starts = np.empty(vectors, dtype=np.uint64)
    record_sizes = np.empty(vectors, dtype=np.uint16)
    page_cursor = first_page
    for page_index, first in enumerate(range(0, vectors, _PAGE_VECTORS)):
        last = min(first + _PAGE_VECTORS, vectors)
        page_base = page_offsets[page_index]
        if page_base != page_cursor or page_base % 16:
            raise ValueError("invalid absolute page offset")

        groups: tuple[list[int], list[int], list[int]] = ([], [], [])
        for vector in range(first, last):
            descriptor = descriptors[vector]
            tag = descriptor >> 12
            if tag == _P8_TAG:
                group, mode, count = 0, 0, 0
            elif tag == _EXACT_TAG:
                group, mode, count = 1, 2, 0
            elif tag <= _MAX_PATCHES:
                group, mode, count = 2, 1, tag
            else:
                raise ValueError("invalid descriptor tag")
            groups[group].append(vector)
            decoded_modes[vector] = mode
            patch_counts[vector] = count

        local_cursor = 0
        for group_vectors in groups:
            for vector in group_vectors:
                descriptor = descriptors[vector]
                relative_offset = descriptor & 0x0FFF
                if relative_offset != local_cursor // 4 or local_cursor % 4:
                    raise ValueError("invalid or noncanonical page record offset")
                mode = int(decoded_modes[vector])
                count = int(patch_counts[vector])
                size = (_P8_BYTES if mode == 0 else _EXACT_BYTES if mode == 2
                        else _p4_record_bytes(count))
                record_start = page_base + local_cursor
                record_end = record_start + size
                if record_end > len(view):
                    raise ValueError("truncated page record")
                record = view[record_start:record_end]
                record_starts[vector] = record_start
                record_sizes[vector] = size
                if mode == 1 and any(record[_P4_BYTES + 3 * count:]):
                    raise ValueError("nonzero delta-record padding")
                local_cursor += size

        page_size = _align(local_cursor, 16)
        page_end = page_base + page_size
        if page_end > len(view) or any(view[page_base + local_cursor:page_end]):
            raise ValueError("invalid page padding or truncated page")
        page_cursor = page_end

    if page_cursor != len(view):
        raise ValueError("trailing bytes after final page")
    return view, decoded_modes, patch_counts, record_starts, record_sizes


def unpack(payload: bytes, donor: np.ndarray) -> np.ndarray:
    """Decode a DVV2 payload to ``float16 [rows, 8, 128]``."""
    # Parse canonical locations, then reconstruct each record only once.
    view, modes, counts, record_starts, record_sizes = _parse_payload(payload, donor)
    rows = donor.shape[0]
    result = np.empty((rows, _HEADS, _CHANNELS), dtype=np.float16)
    vectors = rows * _HEADS
    p8_vectors = np.flatnonzero(modes == 0)
    if p8_vectors.size:
        p8_records = np.stack([
            np.frombuffer(view[int(record_starts[v]):int(record_starts[v] + record_sizes[v])], dtype=np.uint8)
            for v in p8_vectors
        ])
        result.reshape(vectors, _CHANNELS)[p8_vectors] = _decode_p8_batch(p8_records)
    flat_result = result.reshape(vectors, _CHANNELS)
    flat_donor = donor.reshape(vectors, _CHANNELS)
    for vector in range(vectors):
        mode = int(modes[vector])
        if mode == 0:
            continue
        start, size = int(record_starts[vector]), int(record_sizes[vector])
        record = view[start:start + size]
        if mode == 2:
            decoded = np.frombuffer(record, dtype="<f2", count=_CHANNELS).copy()
            if not np.isfinite(decoded).all():
                raise ValueError("nonfinite exact FP16 vector")
        else:
            decoded = _decode_delta(record, flat_donor[vector], int(counts[vector]))
        flat_result[vector] = decoded
    return result

"""Fixed-header GGUF Q4_K/Q6_K down projection codec.

Projection changes only the integer code bits. The caller supplies a target
derived from its activation-aware objective. Every code is chosen against
the float32 value actually decoded by Crystal, with the old code retained
on ties. No scale or minimum is fitted here.
"""
from __future__ import annotations

import operator

import numpy as np

_BLOCK_BYTES = {"Q4_K": 144, "Q6_K": 210}
_CHUNK_BLOCKS = 1024


def _validate(raw, kind, shape):
    if kind not in _BLOCK_BYTES:
        raise ValueError("kind must be Q4_K or Q6_K")
    try:
        rows, cols = (operator.index(x) for x in shape)
    except (TypeError, ValueError):
        raise ValueError("shape must contain two integer dimensions") from None
    if rows <= 0 or cols <= 0 or cols % 256:
        raise ValueError("shape must have positive dimensions and columns divisible by 256")
    size = _BLOCK_BYTES[kind]
    n = rows * (cols // 256)
    try:
        data = np.frombuffer(raw, dtype=np.uint8)
    except (ValueError, TypeError, BufferError):
        raise ValueError("raw must be a contiguous byte buffer") from None
    if data.size != n * size:
        raise ValueError("invalid packed byte count for shape")
    return data.reshape(n, size), (rows, cols)


def _unpack(b, kind):
    """Return codes [block, group, value], scale, and optional minimum."""
    n = len(b)
    if kind == "Q4_K":
        # The two half values are little-endian, even on a big-endian host.
        h = b[:, :4].copy().view("<f2").reshape(n, 2).astype("f4")
        s = b[:, 4:16]
        sc = np.concatenate((s[:, :4] & 63,
                             (s[:, 8:12] & 15) | ((s[:, :4] >> 6) << 4)), axis=1)
        mn = np.concatenate((s[:, 4:8] & 63,
                             (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)), axis=1)
        scale = (h[:, 0, None] * sc.astype("f4"))[:, :, None]
        minimum = (h[:, 1, None] * mn.astype("f4"))[:, :, None]
        q = b[:, 16:].reshape(n, 4, 32)
        codes = np.stack((q & 15, q >> 4), axis=2).reshape(n, 8, 32)
        return codes.astype(np.int16), scale, minimum
    d = b[:, 208:210].copy().view("<f2").reshape(n, 1).astype("f4")
    sc = b[:, 192:208].view(np.int8).astype("f4")
    scale = (d * sc)[:, :, None]
    lo = b[:, :128].reshape(n, 2, 64)
    hi = b[:, 128:192].reshape(n, 2, 32)
    low = np.stack((lo[:, :, :32] & 15, lo[:, :, 32:] & 15,
                    lo[:, :, :32] >> 4, lo[:, :, 32:] >> 4), axis=2)
    high = np.stack(tuple((hi >> shift) & 3 for shift in (0, 2, 4, 6)), axis=2)
    codes = (low | (high << 4)).reshape(n, 16, 16).astype(np.int16) - 32
    return codes, scale, None


def _values(codes, scale, minimum):
    values = codes.astype("f4") * scale
    if minimum is not None:
        values = values - minimum
    return values


def _pack_codes(b, codes, kind):
    n = len(b)
    if kind == "Q4_K":
        q = codes.astype(np.uint8).reshape(n, 4, 2, 32)
        b[:, 16:] = (q[:, :, 0] | (q[:, :, 1] << 4)).reshape(n, 128)
    else:
        q = (codes + 32).astype(np.uint8).reshape(n, 2, 4, 32)
        lo = q & 15
        b[:, :128] = np.concatenate((lo[:, :, 0] | (lo[:, :, 2] << 4),
                                      lo[:, :, 1] | (lo[:, :, 3] << 4)),
                                     axis=2).reshape(n, 128)
        hi = q >> 4
        b[:, 128:192] = (hi[:, :, 0] | (hi[:, :, 1] << 2)
                          | (hi[:, :, 2] << 4) | (hi[:, :, 3] << 6)).reshape(n, 64)


def decode(raw: bytes, kind: str, shape: tuple) -> np.ndarray:
    """Decode a row-major packed matrix to a float32 array."""
    blocks, shape = _validate(raw, kind, shape)
    result = np.empty(shape, dtype=np.float32)
    flat = result.reshape(-1, 256)
    for start in range(0, len(blocks), _CHUNK_BLOCKS):
        b = blocks[start:start + _CHUNK_BLOCKS]
        codes, scale, minimum = _unpack(b, kind)
        if not np.isfinite(scale).all() or (minimum is not None and not np.isfinite(minimum).all()):
            raise ValueError("non-finite quantization header")
        flat[start:start + len(b)] = _values(codes, scale, minimum).reshape(-1, 256)
    return result


def _project_chunk(b, kind, target):
    codes, scale, minimum = _unpack(b, kind)
    if not np.isfinite(scale).all() or (minimum is not None and not np.isfinite(minimum).all()):
        raise ValueError("non-finite quantization header")
    t = target.reshape(codes.shape).astype(np.float64, copy=False)
    if not np.isfinite(t).all():
        raise ValueError("target must contain only finite values")
    values = _values(codes, scale, minimum)
    changed = t != values
    if not changed.any():
        return False

    # Work only on changed values. A zero scale has no distinguishable codes.
    s = np.broadcast_to(scale, codes.shape)[changed].astype(np.float64)
    m = (np.zeros_like(s) if minimum is None
         else np.broadcast_to(minimum, codes.shape)[changed].astype(np.float64))
    goal = t[changed]
    old = codes[changed]
    lo, hi = (0, 15) if kind == "Q4_K" else (-32, 31)
    # Clamp before division to handle even extreme finite target values.
    end0, end1 = lo*s-m, hi*s-m
    bounded = np.clip(goal, np.minimum(end0, end1), np.maximum(end0, end1))
    ideal = np.divide(bounded+m, s, out=np.zeros_like(s), where=s != 0)
    nearest = np.clip(np.rint(ideal), lo, hi).astype(np.int16)
    sf = s.astype("f4")
    mf = m.astype("f4")

    def value(q):
        v = q.astype("f4") * sf
        return v if minimum is None else v - mf

    best = old.copy()
    best_value = values[changed].astype(np.float64)
    # Check neighbors as well as the rounded ideal. Float32 subtraction in
    # Q4_K can shift the midpoint. Midpoint comparisons also avoid
    # cancellation for targets far outside range.
    for q in (nearest, np.maximum(nearest - 1, lo), np.minimum(nearest + 1, hi)):
        v = value(q).astype(np.float64)
        midpoint = (v + best_value) * 0.5
        better = ((v > best_value) & (goal > midpoint)
                  | (v < best_value) & (goal < midpoint))
        best[better] = q[better]
        best_value[better] = v[better]
    different = best != old
    if not different.any():
        return False
    codes[changed] = best
    _pack_codes(b, codes, kind)
    return True


def project(raw: bytes, kind: str, target: np.ndarray) -> bytes:
    """Return nearest legal code bits with unchanged native block headers.

    The target must have shape [output rows, input columns]. Ties preserve
    the original code, including when a scale is zero. Input is never mutated.
    """
    t = np.asarray(target)
    if t.ndim != 2 or t.dtype.kind not in "fiu":
        raise ValueError("target must be a two-dimensional real numeric array")
    blocks, shape = _validate(raw, kind, t.shape)
    # Output blocks are writable views of a copy. Only code bytes are packed.
    output = bytearray(raw)
    out = np.frombuffer(output, dtype=np.uint8).reshape(blocks.shape)
    flat = np.ascontiguousarray(t).reshape(-1, 256)
    for start in range(0, len(blocks), _CHUNK_BLOCKS):
        end = min(start + _CHUNK_BLOCKS, len(blocks))
        _project_chunk(out[start:end], kind, flat[start:end])
    return bytes(output)

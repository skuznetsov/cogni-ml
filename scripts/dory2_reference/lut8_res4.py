"""Signed FP16 residual table for row-major GGUF Q4_K weights.

The first 224 bytes contain seven little-endian FP16 vectors of width 16.
Each subsequent nibble selects a vector for one consecutive group of 16
weights. Codes 0, 1..7, and 8..14 mean identity, positive, and negative
respectively. Code 15 is reserved. The low nibble comes first. The correction
is the selected vector times the native Q4_K group step, d * sc.
"""
from __future__ import annotations

import numpy as np

import lut8_down as down

WIDTH = 16
CENTERS = 7
TABLE_BYTES = WIDTH * CENTERS * 2
_CHUNK_BLOCKS = 1024
_SAMPLE_GROUPS = 32768
_ITERATIONS = 8


def _blocks(raw, shape):
    return down._validate(raw, "Q4_K", shape)


def _values(blocks):
    """Return native values and one step per group of 16."""
    codes, scale, minimum = down._unpack(blocks, "Q4_K")
    if not np.isfinite(scale).all() or not np.isfinite(minimum).all():
        raise ValueError("non-finite Q4_K header")
    native = down._values(codes, scale, minimum).reshape(-1, WIDTH)
    step = np.repeat(scale[:, :, 0], 2, axis=1).reshape(-1)
    return native, step


def _table(blob, ng):
    try:
        data = np.frombuffer(blob, dtype=np.uint8)
    except (TypeError, ValueError, BufferError):
        raise ValueError("residual must be a contiguous byte buffer") from None
    if data.size != TABLE_BYTES + (ng + 1) // 2:
        raise ValueError("invalid residual byte count")
    table = np.frombuffer(data, dtype="<f2", count=WIDTH*CENTERS).reshape(CENTERS, WIDTH).astype("f4")
    if not np.isfinite(table).all():
        raise ValueError("non-finite residual table")
    return table, data[TABLE_BYTES:]


def _ids(nibbles, ng):
    ids = np.empty(ng, dtype="u1")
    ids[::2] = nibbles & 15
    ids[1::2] = nibbles[:ng//2] >> 4
    if np.any(ids == 15):
        raise ValueError("reserved residual selector")
    return ids


def decode(raw: bytes, blob: bytes, shape: tuple) -> np.ndarray:
    """Decode native Q4_K and apply the residual in float32."""
    blocks, shape = _blocks(raw, shape)
    ng = len(blocks)*16
    table, nibbles = _table(blob, ng)
    ids = _ids(nibbles, ng)
    result = np.empty(shape, dtype="f4")
    out = result.reshape(-1, WIDTH)
    for start in range(0, len(blocks), _CHUNK_BLOCKS):
        end = min(start + _CHUNK_BLOCKS, len(blocks))
        native, step = _values(blocks[start:end])
        code = ids[start*16:end*16]
        active = code != 0
        if active.any():
            c = code[active].astype(np.int32)
            index = np.where(c <= CENTERS, c-1, c-1-CENTERS)
            sign = np.where(c <= CENTERS, 1., -1.).astype("f4")
            native[active] += (step[active, None] * table[index]) * sign[:, None]
        out[start*16:end*16] = native
    return result


def _scores(r, w, centers):
    # Small fixed inner dimensions avoid invoking a threaded BLAS per chunk.
    dot = np.einsum("ij,kj->ik", w*r, centers, optimize=False)
    norm = np.einsum("ij,kj->ik", w, centers*centers, optimize=False)
    return 2*np.abs(dot)-norm, dot


def _learn(native, target, step, energy, rng):
    """Weighted signed k-means with an immutable zero center."""
    n, b = native.astype("f8"), target.astype("f8")
    s = step[:, None].astype("f8")
    e = energy
    r = np.divide(b-n, s, out=np.zeros_like(n), where=s != 0)
    w = e*s*s
    maximum = float(w.max())
    if maximum == 0:
        return np.zeros((CENTERS, WIDTH), dtype="<f2").tobytes()
    w /= maximum
    baseline = np.sum(w*r*r, axis=1)
    distance = baseline.copy()
    centers = []
    limit = np.finfo(np.float16).max
    for _ in range(CENTERS):
        total = distance.sum()
        ix = int(rng.choice(len(r), p=distance/total)) if total > 0 else 0
        center = np.clip(r[ix], -limit, limit)
        centers.append(center)
        score, _ = _scores(r, w, np.asarray([center]))
        distance = np.minimum(distance, np.maximum(baseline-score[:, 0], 0))
    c = np.asarray(centers)
    for _ in range(_ITERATIONS):
        score, dot = _scores(r, w, c)
        labels = score.argmax(axis=1)
        valid = score[np.arange(len(r)), labels] > 0
        signs = np.where(dot[np.arange(len(r)), labels] < 0, -1., 1.)
        nxt = c.copy()
        for j in range(WIDTH):
            den = np.bincount(labels[valid], weights=w[valid, j], minlength=CENTERS)
            num = np.bincount(labels[valid], weights=(w*r)[valid, j]*signs[valid],
                              minlength=CENTERS)
            nxt[:, j] = np.divide(num, den, out=c[:, j].copy(), where=den > 0)
        c = np.clip(nxt, -limit, limit)
    return c.astype("<f2").tobytes()


def fit(raw: bytes, bf16: np.ndarray, energy: np.ndarray, seed: int) -> bytes:
    """Fit a residual using training activation energy per input column.

    The target is a float32 matrix of BF16 values. Each selected correction
    must strictly reduce the actual float32 decoded, energy-weighted squared
    error of its group. Unobserved and zero-step groups retain identity.
    """
    target = np.asarray(bf16)
    e = np.asarray(energy)
    if target.ndim != 2 or target.dtype.kind not in "fiu":
        raise ValueError("target must be a two-dimensional real numeric array")
    blocks, shape = _blocks(raw, target.shape)
    if (e.ndim != 1 or e.size != shape[1] or e.dtype.kind not in "fiu"
            or not np.isfinite(e).all() or np.any(e < 0)):
        raise ValueError("energy must be finite nonnegative values per input column")
    if not np.isfinite(target).all():
        raise ValueError("target must be finite")
    target = np.ascontiguousarray(target, dtype="f4").reshape(-1, WIDTH)
    if not np.isfinite(target).all():
        raise ValueError("target must be representable as float32")
    e = e.astype("f8").reshape(-1, WIDTH)
    if not np.isfinite(e).all():
        raise ValueError("energy must be representable as float64")
    maximum = float(e.max())
    if maximum > 0:
        e /= maximum
    # Sample only the required groups without materializing the full matrix.
    ng = len(blocks)*16
    rng = np.random.default_rng(seed)
    sample = rng.choice(ng, size=min(_SAMPLE_GROUPS, ng), replace=False)
    sample_blocks = blocks[sample//16]
    n, s = _values(sample_blocks)
    positions = np.arange(len(sample))*16 + sample % 16
    table_bytes = _learn(n[positions], target[sample], s[positions],
                         e[sample % len(e)], rng)
    table = np.frombuffer(table_bytes, dtype="<f2").reshape(CENTERS, WIDTH).astype("f4")
    ids = np.zeros(ng, dtype="u1")
    for start in range(0, len(blocks), _CHUNK_BLOCKS):
        end = min(start+_CHUNK_BLOCKS, len(blocks))
        native, step = _values(blocks[start:end])
        lo, hi = start*16, end*16
        b = target[lo:hi].astype("f8")
        n = native.astype("f8")
        weights = e[np.arange(lo, hi) % len(e)]
        s = step[:, None].astype("f8")
        residual = b-n
        # Score signed candidates directly in weight space.
        dot = np.einsum("ij,kj->ik", weights*s*residual, table.astype("f8"),
                        optimize=False)
        norm = np.einsum("ij,kj->ik", weights*s*s, table.astype("f8")**2,
                         optimize=False)
        gain = 2*np.abs(dot)-norm
        k = gain.argmax(axis=1)
        sign = np.where(dot[np.arange(len(k)), k] < 0, -1., 1.).astype("f4")
        code = np.where(sign > 0, 1+k, 1+CENTERS+k).astype("u1")
        candidate = native + (step[:, None]*table[k])*sign[:, None]
        candidate64 = candidate.astype("f8")
        improvement = np.sum(weights*(candidate64-n)*((b-n)+(b-candidate64)), axis=1)
        ids[lo:hi] = np.where((gain[np.arange(len(k)), k] > 0) & (improvement > 0),
                              code, 0)
    return table_bytes + (ids[::2] | (ids[1::2] << 4)).tobytes()

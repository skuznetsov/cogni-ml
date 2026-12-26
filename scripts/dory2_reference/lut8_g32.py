"""144-byte Q4_K / group Gaussian P4 codec for 3072-column matrices.

The sign bit of d marks a mixed block. In a mixed block, a scale code
below 8 selects Gaussian P4 and the scale/minimum fields encode its
1..511 multiplier. Other groups retain their original Q4_K fields.
"""
from __future__ import annotations

import numpy as np

_POS_BITS = (0x3da18fb8, 0x3e747262, 0x3ecf6cea, 0x3f158a3a,
             0x3f491a06, 0x3f8408fb, 0x3fb45dcf, 0x4007469a)
_POS = np.asarray(_POS_BITS, dtype="u4").view("f4")
_LEVELS = np.concatenate((-_POS[::-1], _POS))
_CODE_LEVELS = np.concatenate((_POS, -_POS[::-1]))
_MID = (_LEVELS[:-1] + _LEVELS[1:]) * np.float32(.5)
_BLOCK = 144
_BLOCKS = 12
_CHUNK = 256
_STEPS = 4


def _blocks(raw):
    try:
        a = np.frombuffer(raw, dtype="u1")
    except (ValueError, TypeError, BufferError):
        raise ValueError("raw must be a contiguous byte buffer") from None
    if not a.size or a.size % (_BLOCKS * _BLOCK):
        raise ValueError("raw must contain complete 3072-value rows")
    return a.reshape(-1, _BLOCK)


def _fields(b, native=False):
    """Read the two half headers and the eight GGML scale/minimum pairs."""
    h = b[:, :4].copy().view("<u2").reshape(-1, 2)
    tag = (h[:, 0] & 0x8000) != 0
    d_bits = h[:, 0] & 0x7fff
    if (native and tag.any()) or np.any((d_bits & 0x7c00) == 0x7c00):
        raise ValueError("d must be finite and nonnegative in native input")
    if np.any((h[:, 1] & 0x7c00) == 0x7c00):
        raise ValueError("dmin must be finite")
    if np.any(tag & (d_bits == 0)):
        raise ValueError("mixed block must have positive d")
    d = d_bits.copy().view("<f2").astype("f4")
    dm = h[:, 1].copy().view("<f2").astype("f4")
    s = b[:, 4:16]
    sc = np.concatenate((s[:, :4] & 63,
                         (s[:, 8:12] & 15) | ((s[:, :4] >> 6) << 4)), axis=1)
    mn = np.concatenate((s[:, 4:8] & 63,
                         (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)), axis=1)
    selected = tag[:, None] & (sc < 8)
    if np.any(tag & ~selected.any(axis=1)):
        raise ValueError("mixed block must contain a Gaussian group")
    if np.any(selected & (sc == 0) & (mn == 0)):
        raise ValueError("Gaussian scale multiplier must be in 1..511")
    return d, dm, sc, mn, selected


def _codes(b):
    q = b[:, 16:].reshape(-1, 4, 32)
    return np.stack((q & 15, q >> 4), axis=2).reshape(-1, 8, 32)


def _pack_fields(b, sc, mn, q):
    s = b[:, 4:16]
    s[:, :4] = sc[:, :4] | ((sc[:, 4:] >> 4) << 6)
    s[:, 4:8] = mn[:, :4] | ((mn[:, 4:] >> 4) << 6)
    s[:, 8:12] = (sc[:, 4:] & 15) | ((mn[:, 4:] & 15) << 4)
    q = q.reshape(-1, 4, 2, 32)
    b[:, 16:] = (q[:, :, 0] | (q[:, :, 1] << 4)).reshape(-1, 128)


def mask(raw: bytes) -> np.ndarray:
    """Return the Gaussian group mask, shaped [rows, 12, 8]."""
    b = _blocks(raw)
    result = np.empty((len(b), 8), dtype=bool)
    for start in range(0, len(b), _CHUNK):
        end = start + _CHUNK
        result[start:end] = _fields(b[start:end])[-1]
    return result.reshape(-1, 12, 8)


def decode(raw: bytes) -> np.ndarray:
    """Decode packed rows to a float32 matrix."""
    b = _blocks(raw)
    result = np.empty((len(b), 8, 32), dtype="f4")
    for start in range(0, len(b), _CHUNK):
        end = min(start + _CHUNK, len(b))
        chunk = b[start:end]
        d, dm, sc, mn, selected = _fields(chunk)
        q = _codes(chunk)
        v = ((d[:, None] * sc.astype("f4"))[:, :, None] * q.astype("f4")
             - (dm[:, None] * mn.astype("f4"))[:, :, None])
        if selected.any():
            mult = sc.astype("u2") * 64 + mn
            gaussian = (d[:, None] * mult.astype("f4"))[:, :, None] * _CODE_LEVELS[q]
            v[selected] = gaussian[selected]
        result[start:end] = v
    return result.reshape(-1, 3072)


def _gaussian_fit(x, imp, d):
    """Fit each 32-value group, retaining the best rounded multiplier."""
    xf = x.astype("f8")
    # Normalize within each group to avoid overflow without changing its optimum.
    peak = np.max(imp, axis=1, keepdims=True)
    weight = np.divide(imp, peak, out=np.zeros_like(imp), where=peak > 0)
    total = np.sum(weight, axis=1)
    rms = np.sqrt(np.divide(np.sum(weight * xf * xf, axis=1), total,
                            out=np.zeros_like(total), where=total > 0))
    df = d.astype("f8")
    mult = np.clip(np.rint(rms / df), 1, 511).astype("u2")
    best_loss = np.full(len(x), np.inf)
    best_mult = np.empty(len(x), dtype="u2")
    best_codes = np.empty(x.shape, dtype="u1")
    for step in range(_STEPS + 1):
        scale = d * mult.astype("f4")
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            z = x / scale[:, None]
        index = np.searchsorted(_MID, z, side="left")
        c = _LEVELS[index]
        decoded = scale[:, None] * c
        loss = np.sum(weight * (decoded.astype("f8") - xf)**2, axis=1)
        improve = loss < best_loss
        best_loss[improve] = loss[improve]
        best_mult[improve] = mult[improve]
        best_codes[improve] = ((index[improve] + 8) & 15).astype("u1")
        if step == _STEPS:
            break
        cf = c.astype("f8")
        denom = np.sum(weight * cf * cf, axis=1)
        fitted = np.divide(np.sum(weight * xf * cf, axis=1), denom,
                           out=np.zeros_like(denom), where=denom > 0)
        mult = np.clip(np.rint(fitted / df), 1, 511).astype("u2")
    return best_mult, best_codes, best_loss, weight


def fit(raw: bytes, weights: np.ndarray, importance: np.ndarray, *, margin=0.0) -> bytes:
    """Replace groups whose weighted Gaussian loss beats native by margin.

    Native d must be unsigned and finite. Blocks with zero d or any original
    scale code below 8 are left byte-for-byte unchanged to avoid tag collisions.
    """
    b = _blocks(raw)
    w = np.asarray(weights)
    imp = np.asarray(importance)
    if (w.dtype != np.dtype("f4") or w.shape != (len(b) // _BLOCKS, 3072)
            or imp.dtype != np.dtype("f8") or imp.shape != (3072,)):
        raise ValueError("expected float32 [rows,3072] and float64 [3072]")
    if not np.isfinite(imp).all() or np.any(imp < 0):
        raise ValueError("importance must be finite and nonnegative")
    try:
        margin = float(margin)
    except (TypeError, ValueError):
        raise ValueError("margin must be in [0,1]") from None
    if not np.isfinite(margin) or not 0 <= margin <= 1:
        raise ValueError("margin must be in [0,1]")
    out = b.copy()
    w = np.ascontiguousarray(w).reshape(-1, 8, 32)
    importance_groups = imp.reshape(12, 8, 32)
    for start in range(0, len(b), _CHUNK):
        end = min(start + _CHUNK, len(b))
        chunk = b[start:end]
        d, dm, sc, mn, _ = _fields(chunk, native=True)
        x = w[start:end]
        if not np.isfinite(x).all():
            raise ValueError("weights must be finite")
        eligible = (d > 0) & np.all(sc >= 8, axis=1)
        ix = np.flatnonzero(eligible)
        if not len(ix):
            continue
        n = len(ix)
        g = x[ix].reshape(-1, 32)
        iw = np.broadcast_to(importance_groups[(start + ix) % _BLOCKS], (n, 8, 32)).reshape(-1, 32)
        ds = np.repeat(d[ix], 8)
        mult, code, loss, weight = _gaussian_fit(g, iw, ds)
        q = _codes(chunk[ix])
        linear = ((d[ix, None] * sc[ix].astype("f4"))[:, :, None] * q.astype("f4")
                  - (dm[ix, None] * mn[ix].astype("f4"))[:, :, None])
        linear_loss = np.sum(weight * (linear.reshape(-1, 32).astype("f8") - g.astype("f8"))**2, axis=1)
        choose = (loss < (1. - margin) * linear_loss).reshape(n, 8)
        if not choose.any():
            continue
        new_sc, new_mn = sc[ix].copy(), mn[ix].copy()
        mult = mult.reshape(n, 8)
        new_sc[choose] = (mult[choose] >> 6).astype("u1")
        new_mn[choose] = (mult[choose] & 63).astype("u1")
        q[choose] = code.reshape(n, 8, 32)[choose]
        changed = choose.any(axis=1)
        packed = chunk[ix[changed]].copy()
        _pack_fields(packed, new_sc[changed], new_mn[changed], q[changed])
        packed[:, 1] |= 0x80
        out[start + ix[changed]] = packed
    return out.tobytes()

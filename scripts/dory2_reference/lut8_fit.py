"""Offline LUT8 fitting against complete, pre-residual Dory2 FFN outputs.

The table and selectors are matrix-local. The caller supplies decoded BF16
weights, the deployed down projection, and training inputs grouped by logical
visit. Validation inputs must be kept outside this module.
"""
from __future__ import annotations

import ctypes as C
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

_SOURCE = Path(__file__).with_suffix(".cpp")
_BUILD = None


def build_helper(output):
    """Compile the offline helper to an explicitly chosen path."""
    output = Path(output).resolve()
    flags = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
    subprocess.run(["clang++", "-std=c++17", "-O3", *flags, str(_SOURCE),
                    "-o", str(output)], check=True)
    return output


@lru_cache(maxsize=None)
def _library(path):
    global _BUILD
    if path is None:
        _BUILD = tempfile.TemporaryDirectory(prefix="dory2-lut8-")
        path = build_helper(Path(_BUILD.name) / "lut8_fit.dylib")
    lib = C.CDLL(str(path))
    ptr = C.c_void_p
    lib.lut8_group_seeds.argtypes = [ptr, ptr, ptr, C.c_int64]
    lib.lut8_group_seeds.restype = None
    lib.lut8_encode.argtypes = [ptr, ptr, ptr, ptr, ptr, C.c_int64]
    lib.lut8_encode.restype = None
    lib.lut8_stats.argtypes = [ptr, ptr, ptr, ptr, ptr, ptr, C.c_double, C.c_int64, ptr]
    lib.lut8_stats.restype = C.c_double
    return lib


def _f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def _half_table(table):
    # Positive scales must survive the FP16 representation used at runtime.
    table = _f32(table).reshape(256, 2).copy()
    table[:, 0] = np.clip(table[:, 0], 2**-14, 65504)
    table[:, 1] = np.clip(table[:, 1], -65504, 65504)
    return _f32(table.astype("<f2"))


def _seed_table(w, sensitivity, lib):
    groups = w.size // 32
    seeds = np.empty((groups, 3), dtype=np.float32)
    lib.lut8_group_seeds(w.ctypes.data, sensitivity.ctypes.data,
                         seeds.ctypes.data, groups)
    # Approximate each group's reconstruction error in scale and center.
    features = seeds[:, :2].copy()
    features[:, 0] *= np.sqrt(np.float32(21.25))
    masses = seeds[:, 2].copy()
    order = np.argsort(features[:, 0], kind="stable")
    centers = []
    for a in np.array_split(order, min(16, groups)):
        a = a[np.argsort(features[a, 1], kind="stable")]
        for b in np.array_split(a, min(16, len(a))):
            centers.append(np.average(features[b], axis=0, weights=masses[b]))
    centers = _f32(centers)
    if len(centers) < 256:
        centers = np.tile(centers, ((256 + len(centers) - 1)//len(centers), 1))[:256]
    # Bound clustering work while preserving reproducibility.
    sample = np.linspace(0, groups-1, min(groups, 65536), dtype=np.int64)
    f, m = features[sample], masses[sample]
    for _ in range(3):
        counts = np.zeros(256, dtype=np.float64)
        sums = np.zeros((256, 2), dtype=np.float64)
        for start in range(0, len(f), 1024):
            z, weight = f[start:start+1024], m[start:start+1024]
            dist = ((z[:, None, :] - centers[None, :, :])**2).sum(axis=2)
            idx = np.argmin(dist, axis=1)
            counts += np.bincount(idx, weights=weight, minlength=256)
            for d in range(2):
                sums[:, d] += np.bincount(idx, weights=weight*z[:, d], minlength=256)
        keep = counts > 0
        centers[keep] = (sums[keep]/counts[keep, None]).astype(np.float32)
    scale = centers[:, 0] / np.sqrt(np.float32(21.25))
    return _half_table(np.stack((scale, 7.5*scale-centers[:, 1]), axis=1))


def _encode(w, sensitivity, table, lib):
    groups = w.size // 32
    idx = np.empty(groups, dtype=np.uint8)
    codes = np.empty(w.size, dtype=np.uint8)
    lib.lut8_encode(w.ctypes.data, sensitivity.ctypes.data, table.ctypes.data,
                    idx.ctypes.data, codes.ctypes.data, groups)
    return idx, codes


def _stats(w, sensitivity, table, idx, codes, grad, reg, lib):
    stats = np.empty((256, 5), dtype=np.float64)
    error = lib.lut8_stats(w.ctypes.data, sensitivity.ctypes.data, table.ctypes.data,
                           idx.ctypes.data, codes.ctypes.data,
                           None if grad is None else grad.ctypes.data, reg, len(idx),
                           stats.ctypes.data)
    return error, stats


def _solve(stats, damping=0):
    a, b, c, gd, gm = stats.T
    det = a*c-b*b
    good = (c > 0) & (det > 1e-12 * np.maximum(a*c, 1e-30))
    delta = np.zeros((256, 2), dtype=np.float32)
    delta[good, 0] = ((b*gm-c*gd)[good] / det[good]) / (1+damping)
    delta[good, 1] = ((b*gd-a*gm)[good] / det[good]) / (1+damping)
    return delta


def _decode(table, idx, codes, shape):
    p = table[idx]
    return (codes.reshape(-1, 32)*p[:, 0, None]-p[:, 1, None]).reshape(shape)


def pack(table, idx, codes):
    """Pack half2 table, one selector per group and paired 32-value nibbles."""
    q = codes.reshape(-1, 2, 32)
    return (table.astype("<f2").tobytes() + idx.tobytes()
            + (q[:, 0] | (q[:, 1] << 4)).tobytes())


def unpack(packed, shape):
    """Decode a packed LUT8 matrix as float32, for offline checks."""
    n = int(np.prod(shape))
    if n % 64 or len(packed) != 1024 + n//32 + n//2:
        raise ValueError("invalid LUT8 size")
    table = np.frombuffer(packed, dtype="<f2", count=512).reshape(256, 2).astype("f4")
    idx = np.frombuffer(packed, dtype="u1", count=n//32, offset=1024)
    b = np.frombuffer(packed, dtype="u1", count=n//2, offset=1024+n//32).reshape(-1, 32)
    codes = np.stack((b & 15, b >> 4), axis=1).reshape(-1)
    return _decode(table, idx, codes, shape)


def _sumsq(x):
    return np.sum(np.square(x, dtype=np.float64), dtype=np.float64)


class _Objective:
    def __init__(self, up, down, down_quant, x, importance):
        self.up, self.downq, self.x = up, down_quant, x
        self.visits, self.rows, self.width = x.shape
        self.shape = up.shape
        self.target = []
        self.den = []
        down_norm = np.sum(down_quant.astype("f8")**2, axis=0).astype("f4")
        sensitivity = np.zeros_like(up)
        for xv in x:
            a = np.maximum(xv @ up.T, 0)
            y = (a*a) @ down.T
            den = _sumsq(y)
            if not np.isfinite(den) or den <= 0:
                raise ValueError("each visit must have nonzero finite BF16 output")
            self.target.append(y)
            self.den.append(den)
            h = ((2*a)**2).T @ (xv*xv)
            sensitivity += h * (down_norm[:, None] / (self.visits*den))
        self.target = np.stack(self.target)
        # Shrink the diagonal Gauss-Newton metric toward the supplied channel
        # importance, retaining a nonzero prior for inactive neurons.
        if importance is None:
            importance = np.mean(x.astype("f8")**2, axis=(0, 1))
        importance = _f32(importance).reshape(-1).copy()
        if importance.shape != (self.width,) or not np.all(np.isfinite(importance)) or np.any(importance < 0):
            raise ValueError("importance must be a finite nonnegative input-width vector")
        importance = np.maximum(importance, 1e-8)
        importance /= importance.mean()
        row = sensitivity.mean(axis=1)
        row = np.maximum(row, max(float(row.mean())*0.01, 1e-20))
        sensitivity *= 0.9
        sensitivity += (0.1 * row[:, None]) * importance[None, :]
        self.sensitivity = _f32(sensitivity)

    def evaluate(self, pre):
        losses = []
        residuals = []
        for a, target, den in zip(pre, self.target, self.den):
            a = np.maximum(a, 0)
            residual = (a*a) @ self.downq.T - target
            losses.append(_sumsq(residual) / den)
            residuals.append(residual)
        return np.array(losses), residuals

    def gradient(self, pre, residuals):
        grad = np.zeros(self.shape, dtype=np.float32)
        for p, r, x, den in zip(pre, residuals, self.x, self.den):
            # One half of the gradient of the mean normalized squared loss.
            g = (2*np.maximum(p, 0) * (r @ self.downq)) / (self.visits*den)
            grad += g.T @ x
        return grad


def fit(up_bf16, down_bf16, down_quant, train, importance=None, *,
        library=None, table_steps=4, reassign_steps=1, regularization=0.05):
    """Return (packed bytes, evidence) fitted only on the supplied visits.

    train has shape [visit, row, input] or [row, input] for one visit. Both
    down matrices have shape [output, FFN width]. Inputs and weights may be
    decoded BF16 float32 arrays. Equal weight is given to each visit's
    normalized squared output error. The regularizer is a shrunk diagonal
    Gauss-Newton-weighted reconstruction penalty.
    """
    up, down, downq = map(_f32, (up_bf16, down_bf16, down_quant))
    x = _f32(train)
    if x.ndim == 2:
        x = x[None, :, :]
    if (up.ndim != 2 or down.ndim != 2 or downq.shape != down.shape
            or down.shape[1] != up.shape[0] or x.ndim != 3
            or x.shape[2] != up.shape[1] or up.shape[1] % 32 or up.size % 64 or min(x.shape) == 0
            or min(up.shape) == 0 or regularization < 0 or table_steps < 0 or reassign_steps < 0):
        raise ValueError("inconsistent LUT8 fitting shapes or settings")
    if not all(np.isfinite(a).all() for a in (up, down, downq, x)):
        raise ValueError("weights and inputs must be finite")
    lib = _library(None if library is None else str(Path(library).resolve()))
    obj = _Objective(up, down, downq, x, importance)
    s = obj.sensitivity
    table = _seed_table(up, s, lib)
    idx, codes = _encode(up, s, table, lib)
    # Weighted least-squares table refinement with legal FP16 entries.
    for _ in range(3):
        err, stats = _stats(up, s, table, idx, codes, None, 1, lib)
        candidate = _half_table(table + _solve(stats))
        ni, nc = _encode(up, s, candidate, lib)
        ne, _ = _stats(up, s, candidate, ni, nc, None, 0, lib)
        if ne >= err:
            break
        table, idx, codes = candidate, ni, nc

    def state(t, i, q):
        w = _decode(t, i, q, up.shape)
        pre = np.stack([v @ w.T for v in x])
        losses, residuals = obj.evaluate(pre)
        penalty, _ = _stats(up, s, t, i, q, None, 0, lib)
        return pre, losses, residuals, penalty

    pre, losses, residuals, penalty = state(table, idx, codes)
    initial = losses.copy()
    value = float(losses.mean() + regularization*penalty)
    accepted_table, accepted_reassign = 0, 0
    for step in range(table_steps):
        grad = obj.gradient(pre, residuals)
        _, stats = _stats(up, s, table, idx, codes, grad, regularization, lib)
        direction = _solve(stats, damping=0.05)
        del grad
        # A table direction is linear in the decoded weights. Compute its
        # projection once, then check the accepted FP16 table exactly.
        delta_w = _decode(direction, idx, codes, up.shape)
        delta_pre = np.stack([v @ delta_w.T for v in x])
        del delta_w
        moved = False
        for alpha in (1., .5, .25, .125, .0625):
            trial = _half_table(table + alpha*direction)
            if np.array_equal(trial, table):
                continue
            tp = pre + alpha*delta_pre
            tl, _ = obj.evaluate(tp)
            te, _ = _stats(up, s, trial, idx, codes, None, 0, lib)
            if float(tl.mean() + regularization*te) >= value:
                continue
            np_, nl, nr, ne = state(trial, idx, codes)
            nv = float(nl.mean() + regularization*ne)
            if nv < value and np.all(nl <= losses):
                table, pre, losses, residuals, penalty = trial, np_, nl, nr, ne
                value = nv
                accepted_table += 1
                moved = True
                break
        del delta_pre
        if not moved:
            break

    for _ in range(reassign_steps):
        grad = obj.gradient(pre, residuals)
        w = _decode(table, idx, codes, up.shape)
        # Project a diagonally preconditioned step onto legal codes/selectors.
        # Clipping limits the effect of poorly observed weights.
        scales = np.repeat(table[idx, 0], 32).reshape(up.shape)
        g = grad / s + regularization*(w-up)
        del grad
        moved = False
        for eta in (.25, .0625):
            proposal = _f32(w - np.clip(eta*g, -scales, scales))
            ni, nc = _encode(proposal, s, table, lib)
            del proposal
            np_, nl, nr, ne = state(table, ni, nc)
            nv = float(nl.mean() + regularization*ne)
            if nv < value and np.all(nl <= losses):
                idx, codes = ni, nc
                pre, losses, residuals, penalty = np_, nl, nr, ne
                value = nv
                accepted_reassign += 1
                moved = True
                break
        del w, scales, g
        if not moved:
            break
    packed = pack(table, idx, codes)
    evidence = {
        "initial_relative_l2_by_visit": np.sqrt(initial).tolist(),
        "final_relative_l2_by_visit": np.sqrt(losses).tolist(),
        "regularization": float(regularization),
        "weighted_weight_error": float(penalty),
        "objective": value,
        "table_steps_accepted": accepted_table,
        "reassign_steps_accepted": accepted_reassign,
        "bytes": len(packed),
    }
    return packed, evidence

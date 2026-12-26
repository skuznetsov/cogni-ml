"""Training-only alternating refinement of LUT8 up and native GGUF down.

The initial LUT8 bytes are the output of lut8_fit.fit. The down codec keeps
the GGUF block headers fixed and projects proposed weights onto legal codes.
Every accepted pair is checked on the complete pre-residual ReLU-squared FFN
output for each supplied visit. No validation inputs are consumed here.
"""
from __future__ import annotations

import numpy as np
import lut8_fit as lut

_CHUNK = 128
_REG = .05


def _codec():
    import lut8_down
    return lut8_down


def _array(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def _sumsq(a):
    return float(np.sum(np.square(a, dtype=np.float64), dtype=np.float64))


def _read_up(raw, shape):
    n = int(np.prod(shape))
    if n % 64 or len(raw) != 1024 + n//32 + n//2:
        raise ValueError("invalid packed LUT8 size")
    table = np.frombuffer(raw, "<f2", count=512).reshape(256, 2).astype("f4")
    if not np.isfinite(table).all() or np.any(table[:, 0] <= 0):
        raise ValueError("invalid LUT8 table")
    idx = np.frombuffer(raw, "u1", count=n//32, offset=1024)
    nib = np.frombuffer(raw, "u1", count=n//2, offset=1024+n//32).reshape(-1, 32)
    codes = np.empty(n, dtype="u1")
    codes.reshape(-1, 2, 32)[:, 0] = nib & 15
    codes.reshape(-1, 2, 32)[:, 1] = nib >> 4
    return table, idx, codes.reshape(shape)


def _weight(table, idx, codes, lo, hi):
    width = codes.shape[1]
    params = table[idx[lo*width//32:hi*width//32]]
    q = codes[lo:hi].reshape(-1, 32)
    return (q*params[:, 0, None] - params[:, 1, None]).reshape(hi-lo, width)


def _pre_dense(x, w):
    out = np.empty((*x.shape[:2], w.shape[0]), dtype="f4")
    for lo in range(0, len(w), _CHUNK):
        hi = min(lo+_CHUNK, len(w))
        out[:, :, lo:hi] = x @ w[lo:hi].T
    return out


def _pre_lut(x, table, idx, codes):
    out = np.empty((*x.shape[:2], codes.shape[0]), dtype="f4")
    for lo in range(0, len(codes), _CHUNK):
        hi = min(lo+_CHUNK, len(codes))
        out[:, :, lo:hi] = x @ _weight(table, idx, codes, lo, hi).T
    return out


def _evaluate(pre, down, target, den):
    h = np.maximum(pre, 0)**2
    residual = np.stack([hv @ down.T - y for hv, y in zip(h, target)])
    losses = np.array([_sumsq(r)/d for r, d in zip(residual, den)])
    return losses, residual


def _down_direction(pre, residual, den):
    # Solve the damped least-squares problem in sample space. Its matrix
    # has at most visits * rows entries per side, independent of FFN width.
    h = np.maximum(pre, 0)**2
    scale = np.sqrt(1 / (len(den)*np.asarray(den, dtype="f8"))).astype("f4")
    h = (h * scale[:, None, None]).reshape(-1, h.shape[-1])
    r = (residual * scale[:, None, None]).reshape(-1, residual.shape[-1])
    gram = h.astype("f8") @ h.T.astype("f8")
    ridge = max(float(np.trace(gram) / len(gram)) * .25, 1e-30)
    gram.flat[::len(gram)+1] += ridge
    basis = np.linalg.solve(gram, h.astype("f8")).astype("f4")
    return r, basis


def _down_target(native, bf, r, basis, alpha):
    out = np.empty_like(native)
    for lo in range(0, len(native), _CHUNK):
        hi = min(lo+_CHUNK, len(native))
        step = r[:, lo:hi].T @ basis
        step += _REG * (native[lo:hi] - bf[lo:hi])
        out[lo:hi] = native[lo:hi] - alpha*step
    return out


def _table_direction(x, up, down, pre, residual, den, table, idx, codes):
    # Accumulate diagonal weight-space Gauss-Newton statistics a chunk at a
    # time. The table has only 512 parameters and codes remain fixed.
    stats = np.zeros((256, 5), dtype="f8")
    visits, _, width = x.shape
    for lo in range(0, len(up), _CHUNK):
        hi = min(lo+_CHUNK, len(up))
        w = _weight(table, idx, codes, lo, hi)
        grad = np.zeros_like(w)
        sens = np.zeros_like(w)
        down_norm = np.sum(np.square(down[:, lo:hi], dtype="f8"), axis=0).astype("f4")
        for v in range(visits):
            a = np.maximum(pre[v, :, lo:hi], 0)
            gp = 2*a * (residual[v] @ down[:, lo:hi]) / (visits*den[v])
            grad += gp.T @ x[v]
            sens += (((2*a)**2).T @ (x[v]*x[v])) * (down_norm[:, None]/(visits*den[v]))
        grad += _REG*sens*(w-up[lo:hi])
        groups = idx[lo*width//32:hi*width//32]
        entry = np.repeat(groups, 32)
        q = codes[lo:hi].reshape(-1).astype("f4")
        s, g = sens.reshape(-1), grad.reshape(-1)
        for col, values in enumerate((s*q*q, -s*q, s, g*q, -g)):
            stats[:, col] += np.bincount(entry, weights=values, minlength=256)
    return lut._solve(stats, damping=.05)


def refine(up_bf, down_bf, down_native, train, up_bytes, down_bytes, kind, *, pool=False):
    """Return refined bytes and JSON evidence, or the unchanged seed if rejected.

    down_native must be the decoded down_bytes. Only the supplied training
    visits are used. The final pair must improve at least one visit and worsen none.
    """
    up, down, native, x = map(_array, (up_bf, down_bf, down_native, train))
    if x.ndim == 2:
        x = x[None]
    if (kind not in ("Q4_K", "Q6_K") or up.ndim != 2 or down.ndim != 2
            or native.shape != down.shape or down.shape[1] != up.shape[0]
            or x.ndim != 3 or x.shape[2] != up.shape[1] or up.shape[1] % 32
            or min(x.shape) == 0 or min(up.shape) == 0 or min(down.shape) == 0):
        raise ValueError("inconsistent joint refinement shapes or kind")
    if not all(np.isfinite(a).all() for a in (up, down, native, x)):
        raise ValueError("weights and inputs must be finite")
    table, idx, codes = _read_up(up_bytes, up.shape)
    target = np.maximum(_pre_dense(x, up), 0)**2 @ down.T
    den = np.array([_sumsq(y) for y in target])
    if np.any(den <= 0) or not np.isfinite(den).all():
        raise ValueError("each visit must have nonzero finite BF16 output")
    pre = _pre_lut(x, table, idx, codes)
    initial, residual = _evaluate(pre, native, target, den)

    codec = _codec()
    r, basis = _down_direction(pre, residual, den)
    best = None
    # Compare projected steps using actual deployed codes. The pool has one
    # fixed scale so its diagnostics describe exactly one proposal. Scale
    # two won all training searches in the initial 23-matrix sweep.
    if pool:
        from lut8_pool import propose
        energy = np.mean(np.maximum(pre, 0)**4, axis=(0, 1), dtype=np.float64)
    for alpha in ((2.,) if pool else (1., .5, 2.)):
        proposed = _down_target(native, down, r, basis, alpha)
        if pool:
            raw, pool_stats = propose(down_bytes, kind, native, down, proposed, energy)
        else:
            raw = codec.project(down_bytes, kind, proposed)
        del proposed
        if raw == down_bytes:
            continue
        decoded = codec.decode(raw, kind, down.shape)
        if not np.isfinite(decoded).all():
            continue
        losses, _ = _evaluate(pre, decoded, target, den)
        if np.isfinite(losses).all() and (best is None or losses.mean() < best[0]):
            best = (float(losses.mean()), raw, alpha)
        del decoded
    del r, basis

    result_up, result_down = up_bytes, down_bytes
    final = initial.copy()
    selected_alpha, table_steps = 0., 0
    if best is not None and best[0] < initial.mean():
        _, raw, alpha = best
        decoded = codec.decode(raw, kind, down.shape)
        losses, residual = _evaluate(pre, decoded, target, den)
        current_table, current_pre = table, pre
        steps = 0
        # Refit the FP16 table against the revised down projection. Check
        # actual rounded table entries and the full output at every trial.
        for _ in range(2):
            direction = _table_direction(x, up, decoded, current_pre, residual, den,
                                         current_table, idx, codes)
            moved = False
            for scale in (1., .5, .25, .125):
                trial = lut._half_table(current_table + scale*direction)
                if np.array_equal(trial, current_table):
                    continue
                tp = _pre_lut(x, trial, idx, codes)
                tl, tr = _evaluate(tp, decoded, target, den)
                if np.isfinite(tl).all() and tl.mean() < losses.mean():
                    current_table, current_pre = trial, tp
                    losses, residual = tl, tr
                    steps += 1
                    moved = True
                    break
            if not moved:
                break
        if np.all(losses <= initial) and np.any(losses < initial):
            result_up = current_table.astype("<f2").tobytes() + up_bytes[1024:]
            result_down, final = raw, losses
            selected_alpha, table_steps = alpha, steps
        del decoded

    improved = bool(np.any(final < initial))
    evidence = {
        "improved": improved,
        "initial_relative_l2_by_visit": np.sqrt(initial).tolist(),
        "final_relative_l2_by_visit": np.sqrt(final).tolist(),
        "down_step_scale": selected_alpha,
        "table_steps_accepted": table_steps,
        "regularization": _REG,
        "down_changed": result_down != down_bytes,
        "up_changed": result_up != up_bytes,
    }
    if pool:
        evidence["pool"] = pool_stats
    return result_up, result_down, evidence

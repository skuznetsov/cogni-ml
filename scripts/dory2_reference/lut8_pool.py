"""Offline shared correction directions folded into native down-projection codes.

The codebook is learned from training-only BF16 and continuous-proposal
residuals in native quantization-step units. Each 16-value group considers
no edit, a sparse direct projection, and projections onto shared directions.
Only the winning integer codes are stored. Native headers never change.
"""
from __future__ import annotations

import numpy as np

import lut8_down as native_codec

_GROUP = 16
_GROUPS_PER_BLOCK = 16
_DIRECTIONS = 8
_SAMPLES = 4096
_SHORTLIST = 2
_CHUNK_BLOCKS = 1024


def _matrix(a, name):
    a = np.asarray(a)
    if a.ndim != 2 or a.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a real numeric matrix")
    return np.asarray(a, dtype="f4", order="C")


def _groups(b, kind):
    codes, scale, minimum = native_codec._unpack(b, kind)
    codes = codes.reshape(-1, _GROUPS_PER_BLOCK, _GROUP)
    if kind == "Q4_K":
        scale = np.repeat(scale, 2, axis=1)
        minimum = np.repeat(minimum, 2, axis=1)
    return codes, scale, minimum


def _energy_rows(energy, ids):
    return energy.reshape(-1, _GROUP)[ids % (energy.size // _GROUP)]


def _normalized_energy(e):
    high = e.max(axis=1, keepdims=True)
    return np.divide(e, high, out=np.zeros_like(e), where=high > 0).astype("f4")


def _residual_in_steps(goal, base, step):
    diff = goal.astype("f8") - base.astype("f8")
    step = np.broadcast_to(step, diff.shape).astype("f8")
    r = np.divide(diff, step, out=np.zeros_like(diff), where=step != 0)
    return np.clip(r, -4, 4).astype("f4")


def _dot(a, b):
    # Small fixed-width vectors avoid a threaded BLAS launch for every chunk.
    return np.einsum("nd,kd->nk", a, b, optimize=False)


def _learn(blocks, kind, native, bf, target, energy):
    groups = native.size // _GROUP
    rng = np.random.default_rng(4401)
    ids = rng.choice(groups, size=min(groups, _SAMPLES), replace=False)
    _, scale, _ = _groups(blocks[ids // _GROUPS_PER_BLOCK], kind)
    step = scale[np.arange(len(ids)), ids % _GROUPS_PER_BLOCK]
    base = native.reshape(-1, _GROUP)[ids]
    e = _normalized_energy(_energy_rows(energy, ids))
    vectors = []
    weights = []
    for source in (target, bf):
        r = _residual_in_steps(source.reshape(-1, _GROUP)[ids], base, step)
        rms = np.sqrt(np.mean(r*r, axis=1, keepdims=True))
        valid = (rms[:, 0] > 0) & (e.sum(axis=1) > 0) & (step[:, 0] != 0)
        if valid.any():
            vectors.append(r[valid] / rms[valid])
            weights.append(e[valid])
    if not vectors:
        return np.empty((0, _GROUP), dtype="f4"), 0
    z, w = np.concatenate(vectors), np.concatenate(weights)
    count = min(_DIRECTIONS, len(z))
    centers = z[rng.choice(len(z), size=count, replace=False)].copy()
    # Fit lines through the origin. Opposite residuals can share a direction.
    for _ in range(5):
        dot = _dot(w*z, centers)
        norm = _dot(w, centers*centers)
        score = np.divide(dot*dot, norm, out=np.zeros_like(dot), where=norm > 0)
        labels = score.argmax(axis=1)
        sign = np.where(dot[np.arange(len(z)), labels] < 0, -1., 1.).astype("f4")
        new = np.empty_like(centers)
        for j in range(_GROUP):
            den = np.bincount(labels, weights=w[:, j], minlength=count)
            num = np.bincount(labels, weights=w[:, j]*z[:, j]*sign, minlength=count)
            new[:, j] = np.divide(num, den, out=centers[:, j].astype("f8"), where=den > 0)
        length = np.sqrt(np.mean(new*new, axis=1, keepdims=True))
        centers = np.divide(new, length, out=centers.copy(), where=length > 0)
    return centers, len(z)


def _value(codes, scale, minimum):
    return native_codec._values(codes, scale, minimum)


def _nearest(codes, scale, minimum, goal, lo, hi):
    """Nearest native code, retaining the old code for equal values."""
    s = np.broadcast_to(scale, codes.shape).astype("f8")
    m = 0. if minimum is None else np.broadcast_to(minimum, codes.shape).astype("f8")
    ideal = np.divide(goal.astype("f8") + m, s, out=codes.astype("f8"), where=s != 0)
    q = np.clip(np.rint(ideal), lo, hi).astype("i2")
    best = codes.copy()
    bv = _value(best, scale, minimum).astype("f8")
    g = goal.astype("f8")
    for candidate in (q, np.maximum(q-1, lo), np.minimum(q+1, hi)):
        v = _value(candidate, scale, minimum).astype("f8")
        midpoint = (v+bv)*.5
        better = ((v > bv) & (g > midpoint)) | ((v < bv) & (g < midpoint))
        best[better] = candidate[better]
        bv[better] = v[better]
    return best


def _gain(old, new, goal, energy):
    # Factored squared-error difference avoids subtracting two close squares.
    old, new, goal = old.astype("f8"), new.astype("f8"), goal.astype("f8")
    return energy.astype("f8") * (new-old) * ((goal-old)+(goal-new))


def _sse(value, goal, energy):
    d = value.astype("f8") - goal.astype("f8")
    return float(np.sum(energy.astype("f8") * d * d))


def propose(raw: bytes, kind: str, native: np.ndarray, bf: np.ndarray,
            target: np.ndarray, energy: np.ndarray) -> tuple[bytes, dict]:
    """Propose a hybrid code-only update from training data.

    native is the decoded raw matrix, bf is the teacher down matrix, target
    is a continuous full-output proposal, and energy is mean-square hidden
    activation per input channel. The local selection criterion is diagonal
    energy-weighted squared distance to target. It is a proxy for full FFN
    output quality and requires separate held-out evaluation.
    """
    native = _matrix(native, "native")
    bf = _matrix(bf, "bf")
    target = _matrix(target, "target")
    if bf.shape != native.shape or target.shape != native.shape:
        raise ValueError("native, bf, and target must have equal shapes")
    blocks, shape = native_codec._validate(raw, kind, native.shape)
    energy = np.asarray(energy)
    if energy.shape != (shape[1],) or energy.dtype.kind not in "fiu":
        raise ValueError("energy must be a real input-channel vector")
    energy = np.asarray(energy, dtype="f4")
    if not np.isfinite(energy).all() or np.any(energy < 0):
        raise ValueError("energy must be finite and nonnegative")
    headers = (blocks[:, :4] if kind == "Q4_K" else blocks[:, 208:210])
    if not np.isfinite(headers.copy().view("<f2")).all():
        raise ValueError("quantization headers must be finite")
    # Check all inputs before sampling or writing any output.
    for start in range(0, len(blocks), _CHUNK_BLOCKS):
        a, z = start*256, min(start+_CHUNK_BLOCKS, len(blocks))*256
        for x in (native, bf, target):
            if not np.isfinite(x.reshape(-1)[a:z]).all():
                raise ValueError("matrix inputs must be finite")
    centers, training_vectors = _learn(blocks, kind, native, bf, target, energy)
    output = bytearray(raw)
    out = np.frombuffer(output, dtype="u1").reshape(blocks.shape)
    nf, tf = native.reshape(-1, _GROUP), target.reshape(-1, _GROUP)
    lo, hi = (0, 15) if kind == "Q4_K" else (-32, 31)
    stats = dict(dictionary_groups=0, sparse_groups=0, unchanged_groups=0,
                 edited_codes=0, weighted_target_sse_before=0.,
                 weighted_target_sse_after=0., direction_counts=[0]*len(centers))
    for start in range(0, len(blocks), _CHUNK_BLOCKS):
        b = out[start:start+_CHUNK_BLOCKS]
        codes, scale, minimum = _groups(b, kind)
        v = _value(codes, scale, minimum)
        first = start*_GROUPS_PER_BLOCK
        ng = len(b)*_GROUPS_PER_BLOCK
        base = nf[first:first+ng]
        goal = tf[first:first+ng]
        if not np.array_equal(v.reshape(ng, _GROUP), base):
            raise ValueError("native does not match the packed matrix")
        e = _energy_rows(energy, np.arange(first, first+ng))
        s = scale.reshape(ng, 1)
        m = None if minimum is None else minimum.reshape(ng, 1)
        old = codes.reshape(ng, _GROUP)
        # A sparse direct projection changes at most two coordinates/group.
        direct = _nearest(old, s, m, goal, lo, hi)
        dv = _value(direct, s, m)
        gain = _gain(base, dv, goal, e)
        top = np.argpartition(gain, -2, axis=1)[:, -2:]
        sparse = old.copy()
        np.put_along_axis(sparse, top, np.take_along_axis(direct, top, axis=1), axis=1)
        sparse[e == 0] = old[e == 0]
        sv = _value(sparse, s, m)
        sg = _gain(base, sv, goal, e).sum(axis=1)
        winner = old.copy()
        best = np.zeros(ng, dtype="f8")
        route = np.zeros(ng, dtype="i1")  # 0 unchanged, 1 sparse, 2 dictionary
        pick = sg > 0
        winner[pick], best[pick], route[pick] = sparse[pick], sg[pick], 1
        direction = np.full(ng, -1, dtype="i1")
        if len(centers):
            r = _residual_in_steps(goal, base, s)
            w = _normalized_energy(e)
            dot = _dot(w*r, centers)
            norm = _dot(w, centers*centers)
            alpha = np.divide(dot, norm, out=np.zeros_like(dot), where=norm > 0)
            alpha = np.clip(alpha, -4, 4)
            score = 2*alpha*dot-alpha*alpha*norm
            chosen = np.argpartition(score, -min(_SHORTLIST, len(centers)), axis=1)
            chosen = chosen[:, -min(_SHORTLIST, len(centers)):]
            rows = np.arange(ng)
            for column in range(chosen.shape[1]):
                k = chosen[:, column]
                delta = np.rint(alpha[rows, k, None] * centers[k]).astype("i2")
                candidate = np.clip(old + delta, lo, hi).astype("i2")
                candidate[e == 0] = old[e == 0]
                cv = _value(candidate, s, m)
                cg = _gain(base, cv, goal, e).sum(axis=1)
                pick = cg > best
                winner[pick], best[pick], route[pick] = candidate[pick], cg[pick], 2
                direction[pick] = k[pick]
        changed = winner != old
        stats["edited_codes"] += int(changed.sum())
        stats["dictionary_groups"] += int((route == 2).sum())
        stats["sparse_groups"] += int((route == 1).sum())
        stats["unchanged_groups"] += int((route == 0).sum())
        for k in range(len(centers)):
            stats["direction_counts"][k] += int(((route == 2) & (direction == k)).sum())
        stats["weighted_target_sse_before"] += _sse(base, goal, e)
        stats["weighted_target_sse_after"] += _sse(_value(winner, s, m), goal, e)
        if changed.any():
            native_codec._pack_codes(b, winner.reshape(codes.shape) if kind == "Q6_K"
                                     else winner.reshape(-1, 8, 32), kind)
    stats.update(dictionary_size=len(centers), training_vectors=training_vectors,
                 group_width=_GROUP, shortlist=_SHORTLIST)
    return bytes(output), stats

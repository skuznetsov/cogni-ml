"""CPU-only, pre-residual FFN scoring for matrix-local LUT8 up weights.

The packed layout is a 1024-byte little-endian half2 table, one selector
per 32 values, then pairs of 32-value groups packed into low/high nibbles.
The control always uses the original native down projection. A candidate
may supply a separately decoded down matrix.
"""
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _layout(packed, shape):
    if len(shape) != 2:
        raise ValueError("shape must have two dimensions")
    rows, width = (_integer(v, "dimension") for v in shape)
    n = rows * width
    if rows <= 0 or width <= 0 or width % 32 or n % 64:
        raise ValueError("LUT8 requires positive dimensions, width divisible by 32 and size by 64")
    try:
        data = memoryview(packed).cast("B")
    except (TypeError, ValueError) as exc:
        raise ValueError("packed must be a contiguous byte buffer") from exc
    if len(data) != 1024 + n // 32 + n // 2:
        raise ValueError("incorrect LUT8 byte length")
    table = np.frombuffer(data, dtype="<f2", count=512).reshape(256, 2).astype("f4")
    if not np.isfinite(table).all() or np.any(table[:, 0] <= 0):
        raise ValueError("LUT8 table must have finite positive scales and finite minima")
    selectors = np.frombuffer(data, dtype="u1", count=n // 32, offset=1024)
    nibbles = np.frombuffer(data, dtype="u1", count=n // 2, offset=1024 + n // 32).reshape(-1, 32)
    return rows, width, table, selectors, nibbles


def _decode_rows(layout, start, stop):
    rows, width, table, selectors, nibbles = layout
    start = _integer(start, "row_start")
    stop = rows if stop is None else _integer(stop, "row_stop")
    if not 0 <= start <= stop <= rows:
        raise ValueError("invalid LUT8 row range")
    group_ids = np.arange(start * width // 32, stop * width // 32)
    packed = nibbles[group_ids // 2]
    q = np.where((group_ids % 2)[:, None] == 0, packed & 15, packed >> 4)
    pairs = table[selectors[group_ids]]
    return (pairs[:, 0, None] * q - pairs[:, 1, None]).reshape(stop - start, width)


def decode_lut8(packed, shape, row_start=0, row_stop=None):
    """Decode a full matrix or a half-open row slice as float32."""
    return _decode_rows(_layout(packed, shape), row_start, row_stop)


def _matrix(value, name):
    a = np.asarray(value)
    if a.ndim != 2 or not all(a.shape) or a.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a nonempty real matrix")
    return a


def _finite_rows(a, name):
    a = a.astype("f8", copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains nonfinite values")
    return a


def _case_key(key):
    return (isinstance(key, tuple) and len(key) == 2
            and isinstance(key[0], str) and bool(key[0])
            and isinstance(key[1], Integral) and not isinstance(key[1], bool)
            and key[1] >= 0)


def score_cases(cases, *, up_bf, down_bf, up_q4, down_q4, up_lut=None, row_batch=256,
                down_lut=None, up_decoded=None):
    """Score each (prompt, logical visit) on its own exact captured inputs.

    up_q4 and down_q4 are dequantized native weights. The native down
    projection can use a different quantization type, such as Q6_K.
    Pass exactly one candidate, either up_lut bytes or an up_decoded matrix.
    Returns relative L2 errors against the BF16-weight FFN output.
    Float64 accumulation follows the offline full-FFN reference. No residual
    is added. Invalid input or a zero reference norm raises ValueError.
    """
    if not isinstance(cases, Mapping) or not cases:
        raise ValueError("cases must be a nonempty mapping")
    row_batch = _integer(row_batch, "row_batch")
    if row_batch <= 0:
        raise ValueError("row_batch must be positive")
    ub, uq = _matrix(up_bf, "up_bf"), _matrix(up_q4, "up_q4")
    db, dq = _matrix(down_bf, "down_bf"), _matrix(down_q4, "down_q4")
    dl = dq if down_lut is None else _matrix(down_lut, "down_lut")
    hidden, width = ub.shape
    if uq.shape != ub.shape or db.shape != dq.shape or dl.shape != db.shape or db.shape[1] != hidden:
        raise ValueError("inconsistent FFN matrix shapes")
    if (up_lut is None) == (up_decoded is None):
        raise ValueError("expected exactly one candidate up matrix")
    if up_decoded is None:
        layout = _layout(up_lut, ub.shape)
    else:
        up_decoded = _matrix(up_decoded, "up_decoded")
        if up_decoded.shape != ub.shape:
            raise ValueError("inconsistent decoded up shape")
    keys, xs, spans, offset = [], [], [], 0
    for key, value in cases.items():
        if not _case_key(key):
            raise ValueError("invalid case key")
        x = _matrix(value, "captured input")
        if x.shape[1] != width:
            raise ValueError("captured input width does not match up projection")
        x = _finite_rows(x, "captured input")
        keys.append(key)
        xs.append(x)
        spans.append(slice(offset, offset + len(x)))
        offset += len(x)
    x = np.concatenate(xs, axis=0)
    # Store activations only. Stream both weight matrices and outputs by rows.
    acts = [np.empty((len(x), hidden), dtype="f8") for _ in range(3)]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for start in range(0, hidden, row_batch):
                stop = min(start + row_batch, hidden)
                weights = (_finite_rows(ub[start:stop], "up_bf"),
                           _finite_rows(uq[start:stop], "up_q4"),
                           _decode_rows(layout, start, stop).astype("f8") if up_decoded is None
                           else _finite_rows(up_decoded[start:stop], "up_decoded"))
                for act, w in zip(acts, weights):
                    out = x @ w.T
                    np.maximum(out, 0, out=out)
                    np.square(out, out=out)
                    act[:, start:stop] = out
            sums = np.zeros((len(keys), 3), dtype="f8")
            for start in range(0, db.shape[0], row_batch):
                stop = min(start + row_batch, db.shape[0])
                b = _finite_rows(db[start:stop], "down_bf")
                q = _finite_rows(dq[start:stop], "down_q4")
                ref = acts[0] @ b.T
                base = acts[1] @ q.T
                d = q if dl is dq else _finite_rows(dl[start:stop], "down_lut")
                lut = acts[2] @ d.T
                for i, span in enumerate(spans):
                    r = ref[span]
                    sums[i, 0] += np.sum(r * r)
                    sums[i, 1] += np.sum((base[span] - r) ** 2)
                    sums[i, 2] += np.sum((lut[span] - r) ** 2)
            if not np.isfinite(sums).all() or np.any(sums[:, 0] <= 0):
                raise ValueError("nonfinite score or zero reference norm")
            result = {}
            for key, (ref2, base2, lut2) in zip(keys, sums):
                result[key] = {
                    "reference_l2": float(np.sqrt(ref2)),
                    "base_error_l2": float(np.sqrt(base2)),
                    "lut_error_l2": float(np.sqrt(lut2)),
                    "base_relative_l2": float(np.sqrt(base2 / ref2)),
                    "lut_relative_l2": float(np.sqrt(lut2 / ref2)),
                }
            return result
    except FloatingPointError as exc:
        raise ValueError("nonfinite FFN computation") from exc


def gate_scores(scores, expected_cases):
    """Require every authoritative prompt/visit case and one strict improvement.

    The caller supplies the layout's expected cases. A physical matrix can
    have one or two logical visits. Every prompt must cover the same visits.
    """
    def reject(reason):
        return {"accepted": False, "reason": reason}

    try:
        expected = list(expected_cases)
        if not expected or not all(_case_key(k) for k in expected):
            return reject("invalid expected cases")
        if len(set(expected)) != len(expected):
            return reject("duplicate expected case")
        visits = {}
        for prompt, visit in expected:
            visits.setdefault(prompt, set()).add(visit)
        visit_sets = list(visits.values())
        if len(visit_sets[0]) not in (1, 2) or any(v != visit_sets[0] for v in visit_sets):
            return reject("inconsistent visit coverage")
        if not isinstance(scores, Mapping) or set(scores) != set(expected):
            return reject("missing or unexpected cases")
        strict = False
        per_case = []
        for key in expected:
            record = scores[key]
            if not isinstance(record, Mapping):
                return reject("invalid score")
            base, lut = record.get("base_relative_l2"), record.get("lut_relative_l2")
            if any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v < 0
                   for v in (base, lut)):
                return reject("invalid score")
            if lut > base:
                return reject("candidate is worse on a case")
            strict |= lut < base
            per_case.append({"case": key, "base_relative_l2": float(base),
                             "lut_relative_l2": float(lut)})
        if not strict:
            return reject("no strict improvement")
        return {"accepted": True, "reason": "all cases no worse and at least one strict win",
                "per_case": per_case}
    except (TypeError, ValueError, OverflowError):
        return reject("invalid gate input")


def decision(scores, expected):
    """Record both gates separately, requiring exact case coverage overall."""
    result = {}
    for split, keys in expected.items():
        subset = {k: scores[k] for k in keys if k in scores}
        gate = gate_scores(subset, keys)
        result[split] = dict(accepted=gate["accepted"], reason=gate["reason"],
                             scores=[dict(prompt=k[0], visit=k[1], **v) for k, v in subset.items()])
    ok = (set(scores) == set(expected["select"] + expected["audit"])
          and all(v["accepted"] for v in result.values()))
    return dict(format="lut8" if ok else "q4_k", **result)

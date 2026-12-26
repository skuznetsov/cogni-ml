"""CPU selection and native stream packing for mixed Q5_K/Q6_K FFN down."""
from __future__ import annotations

import numpy as np

_BLOCK = 256
_SAMPLE_CHUNK = 64
_ROW_CHUNK = 32


def _matrix(a, name):
    a = np.asarray(a, dtype="f4")
    if a.ndim != 2 or not all(a.shape) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return a


def rank_blocks(training, up, native_up, teacher, q6, q5):
    """Rank each row's blocks by worst-visit regularized change in FFN loss.

    Each visit is a matrix of input rows. The baseline uses native up and Q6
    down, and the target uses BF16 up and down. A single block is replaced at
    a time. The extra positive terms discourage cancellation and penalize
    weight changes in poorly observed channels. Ties retain column order.
    """
    up = _matrix(up, "up")
    native_up = _matrix(native_up, "native_up")
    teacher, q6, q5 = (_matrix(a, name) for a, name in
                        ((teacher, "teacher"), (q6, "q6"), (q5, "q5")))
    width, inputs = up.shape
    rows = len(teacher)
    if (native_up.shape != up.shape or teacher.shape != (rows, width)
            or q6.shape != teacher.shape or q5.shape != teacher.shape
            or width % _BLOCK or width // _BLOCK > 256):
        raise ValueError("inconsistent FFN shapes")
    try:
        visits = [_matrix(x, "visit") for x in training]
    except TypeError as exc:
        raise ValueError("training must contain visits") from exc
    if not visits or any(x.shape[1] != inputs for x in visits):
        raise ValueError("training must contain matching visits")

    blocks = width // _BLOCK
    worst = np.full((rows, blocks), -np.inf, dtype="f8")
    for x in visits:
        changes = np.zeros((rows, blocks), dtype="f8")
        energy = np.zeros(rows, dtype="f8")
        h_energy = np.zeros(blocks, dtype="f8")
        for start in range(0, len(x), _SAMPLE_CHUNK):
            samples = x[start:start+_SAMPLE_CHUNK]
            h = np.maximum(samples @ native_up.T, 0)**2
            hb = np.maximum(samples @ up.T, 0)**2
            h_energy += np.sum(h.reshape(-1, blocks, _BLOCK).astype("f8")**2,
                               axis=(0, 2)) / _BLOCK
            for lo in range(0, rows, _ROW_CHUNK):
                hi = min(lo+_ROW_CHUNK, rows)
                target = hb @ teacher[lo:hi].T
                residual = h @ q6[lo:hi].T - target
                energy[lo:hi] += np.sum(target.astype("f8")**2, axis=0)
                dw = (q5[lo:hi] - q6[lo:hi]).reshape(hi-lo, blocks, _BLOCK)
                # d is the exact output change for each isolated block.
                h_blocks = h.reshape(-1, blocks, _BLOCK).transpose(1, 0, 2)
                d = (h_blocks @ dw.transpose(1, 2, 0)).transpose(1, 2, 0).astype("f8")
                changes[lo:hi] += (2*np.einsum("nr,nrb->rb", residual.astype("f8"), d)
                                    + 1.25*np.sum(d*d, axis=0))
        # The floor uses mean activation energy in each block, including
        # channels silent on this visit. h_energy is summed over samples.
        for lo in range(0, rows, _ROW_CHUNK):
            hi = min(lo+_ROW_CHUNK, rows)
            dw = (q5[lo:hi] - q6[lo:hi]).reshape(hi-lo, blocks, _BLOCK)
            changes[lo:hi] += .05*np.sum(dw.astype("f8")**2, axis=2)*h_energy
        score = changes / np.maximum(energy[:, None], 1e-30)
        if not np.isfinite(score).all():
            raise ValueError("nonfinite ranking score")
        np.maximum(worst, score, out=worst)
    return np.argsort(worst, axis=1, kind="stable")


def _order(order, rows=None, blocks=None):
    order = np.asarray(order)
    if (order.ndim != 2 or not all(order.shape) or order.dtype.kind not in "iu"
            or (rows is not None and order.shape[0] != rows)
            or (blocks is not None and order.shape[1] != blocks)
            or order.shape[1] > 256):
        raise ValueError("invalid block order")
    if not np.all(np.sort(order, axis=1) == np.arange(order.shape[1])):
        raise ValueError("each order row must be a permutation")
    return order.astype(np.intp, copy=False)


def _count(n5, blocks):
    if isinstance(n5, (bool, np.bool_)) or not isinstance(n5, (int, np.integer)):
        raise ValueError("n5 must be an integer")
    if not 0 <= n5 <= blocks or (blocks == 48 and n5 % 4):
        raise ValueError("invalid Q5 block count")
    return int(n5)


def mix(q6, q5, order, n5):
    """Return decoded weights in original column order."""
    q6, q5 = _matrix(q6, "q6"), _matrix(q5, "q5")
    if q5.shape != q6.shape or q6.shape[1] % _BLOCK:
        raise ValueError("invalid weight shapes")
    rows, width = q6.shape
    blocks = width // _BLOCK
    order = _order(order, rows, blocks)
    n5 = _count(n5, blocks)
    out = q6.copy().reshape(rows, blocks, _BLOCK)
    index = (np.arange(rows)[:, None], order[:, :n5])
    out[index] = q5.reshape(rows, blocks, _BLOCK)[index]
    return out.reshape(rows, width)


def _raw(a, rows, blocks, size):
    if isinstance(a, (bytes, bytearray, memoryview)):
        a = np.frombuffer(a, dtype="u1")
    else:
        a = np.asarray(a)
        if a.dtype != np.uint8:
            raise ValueError("raw blocks must be bytes or uint8")
    if a.size != rows*blocks*size:
        raise ValueError("invalid raw block length")
    return a.reshape(rows, blocks, size)


def pack(raw6, raw5, order, n5):
    """Pack Q5 blocks, Q6 blocks, then per-row sorted original column IDs."""
    order = _order(order)
    rows, blocks = order.shape
    n5 = _count(n5, blocks)
    raw6 = _raw(raw6, rows, blocks, 210)
    raw5 = _raw(raw5, rows, blocks, 176)
    five = np.sort(order[:, :n5], axis=1)
    six = np.sort(order[:, n5:], axis=1)
    row = np.arange(rows)[:, None]
    return (raw5[row, five].tobytes() + raw6[row, six].tobytes()
            + np.concatenate((five, six), axis=1).astype("u1").tobytes())

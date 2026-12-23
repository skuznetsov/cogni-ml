"""CPU factorial readout for fabric, ink, radius and density features."""

from itertools import product

import numpy as np


FACTORS = tuple(product(range(2), repeat=4))


def _features(value):
    x = np.asarray(value, dtype=np.float64)
    if x.ndim != 3 or x.shape[:2] != (2, 16) or x.shape[2] < 1:
        raise ValueError("features must have shape (2, 16, D), D >= 1")
    if not np.isfinite(x).all():
        raise ValueError("features must be finite")
    return x


def _pairs(factor):
    """Indices differing only in the selected factor, low then high."""
    return [
        (i, FACTORS.index(bits[:factor] + (1,) + bits[factor + 1 :]))
        for i, bits in enumerate(FACTORS)
        if bits[factor] == 0
    ]


def fit(train):
    """Fit raw balanced contrasts and their minimum-norm dual on calibration only.

    Rank-deficient fits use the truncated pseudoinverse. Inspect rank before
    interpreting individual coordinates, which can then be non-identifiable.
    """
    x = _features(train)
    contrasts = []
    for factor in range(4):
        low, high = np.asarray(_pairs(factor)).T
        contrasts.append((x[:, high] - x[:, low]).reshape(16, -1))
    axes = np.stack([c.mean(axis=0) for c in contrasts])
    u, singular, vt = np.linalg.svd(axes, full_matrices=False)
    tol = np.finfo(float).eps * max(axes.shape) * singular[0]
    keep = singular > tol
    inverse = np.zeros_like(singular)
    inverse[keep] = 1 / singular[keep]
    dual = (vt.T * inverse) @ u.T
    norms = np.linalg.norm(axes, axis=1)
    denom = norms[:, None] * norms[None, :]
    cosine = np.divide(axes @ axes.T, denom, out=np.zeros((4, 4)), where=denom > 0)
    # The leading singular value measures common direction strength across pairs.
    contrast_singular = [np.linalg.svd(c, compute_uv=False) for c in contrasts]
    return dict(
        axes=axes,
        center=x.mean(axis=(0, 1)),
        singular=singular,
        cosine=cosine,
        dual=dual,
        rank=int(keep.sum()),
        rank_tolerance=float(tol),
        contrast_singular=contrast_singular,
    )


def evaluate(model, test):
    """Evaluate fixed calibration coordinates on two held-out layouts.

    Counts use strict comparisons. Zero coordinates and equal pair scores
    are not hits. Predictions are binary labels, or null for exact zero.
    Matched ordering compares radius/density on equal-area swaps only.
    """
    x = _features(test)
    center = np.asarray(model["center"])
    dual = np.asarray(model["dual"])
    if center.shape != (x.shape[2],) or dual.shape != (x.shape[2], 4):
        raise ValueError("model and test feature dimensions differ")
    scores = (x - center) @ dual
    labels = np.asarray(FACTORS)
    signed = scores * (2 * labels[None, :, :] - 1)
    hits = signed > 0
    matched_mask = labels[:, 2] != labels[:, 3]
    pair_counts = []
    for factor in range(4):
        low, high = np.asarray(_pairs(factor)).T
        pair_counts.append(int(np.count_nonzero(scores[:, high, factor] > scores[:, low, factor])))
    # Equal-area swaps keep fabric and ink fixed while exchanging radius/density.
    swaps = [
        (FACTORS.index((f, i, 0, 1)), FACTORS.index((f, i, 1, 0)))
        for f, i in product(range(2), repeat=2)
    ]
    small_dense, large_sparse = np.asarray(swaps).T
    matched_order = [
        int(np.count_nonzero(scores[:, large_sparse, 2] > scores[:, small_dense, 2])),
        int(np.count_nonzero(scores[:, small_dense, 3] > scores[:, large_sparse, 3])),
    ]
    predictions = np.where(scores > 0, 1, np.where(scores < 0, 0, None))
    return dict(
        correct=hits.sum(axis=(0, 1)).tolist(),
        per_layout=hits.sum(axis=1).tolist(),
        matched=hits[:, matched_mask, :].sum(axis=(0, 1)).tolist(),
        pairs=pair_counts,
        predictions=predictions.tolist(),
        matched_order=matched_order,
    )

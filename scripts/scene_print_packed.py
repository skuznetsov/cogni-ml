"""CPU ridge readout of synthetic print masks from clean VAE latents.

Qwen tokens directly cover 16x16 pixels with 64 channels. Ideogram's
128-channel token packs four row-major 32-channel 8x8 subcells. The latter
are unpacked before fitting a shared local readout at subcell resolution.
"""

import numpy as np


def _grid(z):
    z = np.asarray(z, dtype=np.float32)
    if z.shape not in ((1024, 64), (1024, 128)) or not np.isfinite(z).all():
        raise ValueError("Expected finite packed latents of shape (1024, 64 or 128)")
    if z.shape[1] == 64:
        return z.reshape(32, 32, 64)
    return z.reshape(32, 32, 2, 2, 32).transpose(0, 2, 1, 3, 4).reshape(64, 64, 32)


def _mask(mask):
    mask = np.asarray(mask)
    if mask.shape != (512, 512) or mask.dtype != np.bool_:
        raise ValueError("Expected a 512x512 boolean mask")
    return mask


def _patches(image, side):
    n = 512 // side
    return image.reshape(n, side, n, side).transpose(0, 2, 1, 3).reshape(n * n, side * side)


def _image(patches, side):
    n = 512 // side
    return patches.reshape(n, n, side, side).transpose(0, 2, 1, 3).reshape(512, 512)


def _neighbors(grid):
    h, w, c = grid.shape
    padded = np.pad(grid, ((1, 1), (1, 1), (0, 0)), mode="edge")
    return np.concatenate(
        [padded[y : y + h, x : x + w] for y in range(3) for x in range(3)], axis=-1
    ).reshape(h * w, 9 * c)


def fit(samples):
    """Fit on (z, dress, print) triples. Use only mostly interior cells.

    The fixed ridge penalty and class-prior adjustment are shared across
    models. Each output phase has its own coefficients, shared over space.
    """
    xs, ys = [], []
    channels = None
    for z, dress, printed in samples:
        grid = _grid(z)
        if channels is None:
            channels = np.asarray(z).shape[1]
        elif channels != np.asarray(z).shape[1]:
            raise ValueError("Cannot mix VAE layouts in one fit")
        dress, printed = _mask(dress), _mask(printed)
        if np.any(printed & ~dress):
            raise ValueError("Print must lie inside the dress")
        side = 512 // grid.shape[0]
        keep = _patches(dress, side).mean(axis=1) >= 0.98
        xs.append(_neighbors(grid)[keep])
        ys.append(_patches(printed, side)[keep])
    if not xs or not sum(len(x) for x in xs):
        raise ValueError("No interior calibration cells")
    x = np.concatenate(xs).astype(np.float64)
    y = np.concatenate(ys).astype(np.float64)
    prior = float(y.mean())
    if not 0 < prior < 1:
        raise ValueError("Calibration needs both print and non-print pixels")
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.maximum(scale, 1e-6)
    x = (x - center) / scale
    bias = y.mean(axis=0)
    # Normalize the Gram matrix so the penalty does not depend on sample count.
    gram = x.T @ x / len(x)
    gram.flat[:: len(gram) + 1] += 0.05
    weights = np.linalg.solve(gram, x.T @ (y - bias) / len(x))
    return dict(
        channels=channels, center=center, scale=scale, bias=bias, weights=weights, prior=prior
    )


def predict(model, z, dress):
    """Return foreground scores in [0, 1], with balanced threshold 0.5."""
    grid = _grid(z)
    if np.asarray(z).shape[1] != model["channels"]:
        raise ValueError("Model and latent layout differ")
    dress = _mask(dress)
    x = (_neighbors(grid) - model["center"]) / model["scale"]
    p = np.clip(x @ model["weights"] + model["bias"], 0, 1)
    # Convert the fitted probability to equal-prior odds for thresholding.
    prior = model["prior"]
    score = p * (1 - prior) / (p * (1 - prior) + (1 - p) * prior)
    out = _image(score, 512 // grid.shape[0]).astype(np.float32)
    out[~dress] = 0
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite prediction")
    return out


def fit_classes(samples):
    """Regress phase-wise occupancy of cloth, ink and bag from all native cells."""
    xs, ys = [], []
    for z, labels in samples:
        grid = _grid(z)
        side = 512 // len(grid)
        xs.append(_neighbors(grid))
        ys.append(
            np.column_stack(
                [_patches(a, side) for a in (np.isin(labels, (1, 2)), labels == 2, labels == 3)]
            )
        )
    x = np.vstack(xs).astype(float)
    y = np.vstack(ys).astype(float)
    center, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    x = (x - center) / scale
    bias = y.mean(0)
    g = x.T @ x / len(x)
    g.flat[:: len(g) + 1] += 0.05
    w = np.linalg.solve(g, x.T @ (y - bias) / len(x))
    return center, scale, bias, w


def predict_classes(model, z):
    center, scale, bias, w = model
    grid = _grid(z)
    scores = (_neighbors(grid) - center) / scale @ w + bias
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite occupancy")
    cloth, ink, bag = (_image(part, 512 // len(grid)) for part in np.split(scores, 3, axis=1))
    labels = np.zeros_like(cloth, np.uint8)
    labels[cloth >= 0.5] = 1
    labels[(cloth >= 0.5) & (ink >= 0.5)] = 2
    labels[(bag >= 0.5) & (bag > cloth)] = 3
    return labels

"""Learn a two-axis token response from prior photographs and sparse tracks."""

import numpy as np
from scipy.ndimage import uniform_filter

from qwen4_drag_train import unit_tokens
from scene_bodice_probe import load_fields
from scene_photo_cases import PAIRS
from scene_photo_probe import reach, translate
from scene_pivot_trace import read

KINDS = ("qwen", "ideo", "geometry")
RIDGES = (0.0003, 0.003, 0.03, 0.3, 3.0, 30.0, 300.0)
GRID = np.indices((32, 32))[::-1].transpose(1, 2, 0)


def image_descriptors(tokens):
    """Cache pointwise and local appearance. No object labels or observed flow."""
    if tokens is None:
        return None
    if tokens.ndim != 2 or len(tokens) != 1024 or not np.isfinite(tokens).all():
        raise ValueError("Invalid tokens")
    x = unit_tokens(tokens.astype(float)).reshape(32, 32, -1)
    smooth = uniform_filter(x, size=(5, 5, 1), mode="reflect")
    mag = np.linalg.norm(smooth, axis=-1)
    smooth /= np.maximum(mag, 1e-8)[..., None]
    return x, smooth, mag


def features(image, grip):
    """Local response bases. All positions and the click use the same VAE grid."""
    grip = np.asarray(grip)
    if grip.shape != (2,) or not ((grip >= 0) & (grip < 512)).all():
        raise ValueError("Invalid grip")
    x, y = grip.astype(int) // 16
    delta = GRID - [x, y]
    r = np.linalg.norm(delta, axis=-1)
    nx, ny = (delta / np.maximum(1, r)[..., None]).transpose(2, 0, 1)
    near = np.exp(-0.5 * (r / 4) ** 2)
    base = (r == 0).astype(float)
    # The residual vanishes exactly at the grip. Far tokens are weakly coupled.
    window = (r > 0) * np.exp(-0.5 * (r / 11) ** 2)
    f = [np.ones_like(r), near, r / 10, ny, nx**2 - ny**2, (GRID[..., 1] - 15.5) / 16]
    if image is not None:
        z, smooth, mag = image
        f.extend(
            [
                (z * z[y, x]).sum(-1),
                (smooth * smooth[y, x]).sum(-1),
                (z * smooth).sum(-1),
                mag,
                np.full_like(r, mag[y, x]),
                np.abs(mag - mag[y, x]),
            ]
        )
    # Reflecting the photograph left-right reverses cross-axis coupling only.
    # Vertical asymmetry is allowed. This describes a full, non-symmetric 2x2 map.
    even = np.stack(f, axis=-1) * window[..., None]
    odd = np.concatenate([even * nx[..., None], even * (nx * ny)[..., None]], axis=-1)
    return base, even, odd


def response(image, grip, weights):
    """Coefficients in the same dx,dy,dx²,dx*dy,dy² order as the photo viewer."""
    base, even, odd = features(image, grip)
    coeff = translate(base).astype(float)
    n = even.shape[-1]
    if weights.shape != (3 * n, 2) or not np.isfinite(weights).all():
        raise ValueError("Bad response weights")
    diag = even @ weights[:n]
    cross = odd @ weights[n:]
    for i in (0, 1):
        coeff[i, i] += diag[..., i]
        coeff[1 - i, i] += cross[..., i]
    return coeff


def examples(cache, tracks, fixed):
    """Use different drags from a real pair without pretending they are new photos."""
    xy = np.asarray([row[:2] for row in tracks.values()] + fixed)
    motion = np.zeros_like(xy, dtype=float)
    motion[: len(tracks)] = np.asarray([row[2:] for row in tracks.values()]) - xy[: len(tracks)]
    batches = []
    for j in range(len(tracks)):
        drag = motion[j]
        if np.linalg.norm(drag) < 24:
            continue
        idx = np.flatnonzero(np.arange(len(xy)) != j)
        x, y = (xy[idx] // 16).T
        b, even, odd = features(cache, xy[j])
        design = np.stack(
            [
                np.concatenate([even[y, x] * drag[i], odd[y, x] * drag[1 - i]], axis=1)
                for i in (0, 1)
            ],
            axis=-1,
        )
        target = motion[idx] - b[y, x, None] * drag
        batches.append((design, target, idx < len(tracks)))
    if not batches:
        raise ValueError("No usable drags")
    return tuple(np.concatenate(xs) for xs in zip(*batches))


def fit(groups, ridge):
    """Balance scenes and give mobile and fixed landmarks equal total weight."""
    if not groups or ridge <= 0:
        raise ValueError("Need training groups and positive regularization")
    rows, labels = [], []
    for x, y, mobile in groups.values():
        if not mobile.any() or mobile.all():
            raise ValueError("Missing mobile or fixed supervision")
        count = np.where(mobile, mobile.sum(), (~mobile).sum())
        w = np.sqrt(0.5 / (count * len(groups))) / 64.0
        rows.append(x * w[:, None, None])
        labels.append(y * w[:, None])
    x = np.concatenate(rows)
    y = np.concatenate(labels)
    # Fit the x and y rows independently. The off-diagonal entries are free.
    return np.stack(
        [
            np.linalg.solve(a.T @ a + ridge * np.eye(a.shape[1]), a.T @ b)
            for a, b in zip(x.transpose(2, 0, 1), y.T)
        ],
        axis=1,
    )


def select(groups):
    """Hold out entire previous sequences when choosing the ridge penalty."""
    scores = {}
    for ridge in RIDGES:
        folds = []
        for held, (x, y, mobile) in groups.items():
            w = fit({k: v for k, v in groups.items() if k != held}, ridge)
            err = np.linalg.norm(np.einsum("nfc,fc->nc", x, w) - y, axis=1)
            folds.append([float(err[mobile].mean()), float(err[~mobile].mean())])
        scores[ridge] = np.mean(folds, axis=0).tolist()
    # The all-static solution wins if anchor error is averaged with mobile
    # error. Select by mobile error and always report anchor drift separately.
    best = min(scores, key=lambda r: scores[r][0])
    return fit(groups, best), dict(ridge=best, cv=scores)


def train(previous):
    info = read(previous / "design.json")
    if set(info["images"]) != set(PAIRS):
        raise ValueError("Expected only the previous seven source frames")
    models, audit = {}, {}
    for kind in KINDS:
        fields = load_fields(previous, kind, info) if kind != "geometry" else {}
        groups = {}
        for key, (_, tracks, anchors) in PAIRS.items():
            group = key.rstrip("0123456789")
            batch = examples(image_descriptors(fields.get(key)), tracks, anchors)
            groups.setdefault(group, []).append(batch)
        groups = {k: tuple(np.concatenate(v) for v in zip(*rows)) for k, rows in groups.items()}
        models[kind], audit[kind] = select(groups)
        audit[kind]["rows"] = {k: len(v[1]) for k, v in groups.items()}
    return models, audit


def predict(models, tokens, grip):
    """No case, targets or other frames. One matrix per image token."""
    out = {}
    for kind, name in (("qwen", "Qwen"), ("ideo", "Ideogram")):
        out[name + " vector"] = response(image_descriptors(tokens[kind]), grip, models[kind])
        out[name + " scalar"] = translate(reach(tokens[kind], grip))
    out["Geometry vector"] = response(None, grip, models["geometry"])
    out["Distance"] = translate(reach(None, grip))
    out["Grip only"] = translate(features(None, grip)[0])
    out["Stationary"] = translate(0)
    return out

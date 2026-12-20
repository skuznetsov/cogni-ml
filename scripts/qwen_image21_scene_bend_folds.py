"""Conservative RGB crease proposals for inspection, not a cloth-fold classifier."""

import numpy as np
from scipy import ndimage as ndi


def fold_candidates(control, bent, valid, *, faint=False):
    """Compare RGB images in [0, 255] on an eligible sleeve interior mask.

    Return candidate pixel count and component centers in image (x, y) coordinates.
    The denominator is the supplied mask count, including its untested border.
    """
    control = np.asarray(control, dtype=np.float32)
    bent = np.asarray(bent, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if (
        control.shape != bent.shape
        or control.shape != (*valid.shape, 3)
        or valid.ndim != 2
    ):
        raise ValueError("expected matching H x W x 3 images and H x W mask")
    if not (np.isfinite(control).all() and np.isfinite(bent).all()):
        raise ValueError("RGB images must be finite")
    # Secondary sensitivity check for short, dark sleeve ridges. Use both
    # configurations on the existing texture as well as on the residual.
    contrast, excess, reach, minimum = (3, 2, 1, 4) if faint else (9, 7, 2, 8)
    pixels = int(valid.sum())
    empty = {"count": 0, "pixels": pixels, "candidates": []}
    if not pixels:
        return empty

    # Leave enough room for both flanks and the along-crease support check.
    interior = ndi.binary_erosion(valid, iterations=5, border_value=0)
    if not interior.any():
        return empty
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    old = ndi.gaussian_filter(control @ weights, 0.8)
    new = ndi.gaussian_filter(bent @ weights, 0.8)
    yy, xx = np.indices(valid.shape, dtype=np.float32)

    def sample(a, dy, dx):
        return ndi.map_coordinates(a, [yy + dy, xx + dx], order=1, mode="nearest")

    def valley(a, dy, dx):
        # Both flanks must be brighter than the center.
        return np.minimum(sample(a, dy, dx), sample(a, -dy, -dx)) - a

    detected = np.zeros(valid.shape, bool)
    strength = np.zeros(valid.shape, np.float32)
    for angle in np.arange(8) * np.pi / 8:
        ny, nx = np.sin(angle), np.cos(angle)
        response = valley(new, 3 * ny, 3 * nx)
        baseline = valley(old, 3 * ny, 3 * nx)
        # A one-pixel displaced existing crease should still veto the proposal.
        baseline = ndi.maximum_filter(baseline, size=5)
        gain = response - np.maximum(baseline, 0)
        strong = (response >= contrast) & (gain >= excess) & interior
        # Require support along the tangent in both directions.
        tangent_y, tangent_x = nx, -ny
        support = (
            sample(strong.astype(np.float32), reach * tangent_y, reach * tangent_x)
            >= 0.75
        ) & (
            sample(strong.astype(np.float32), -reach * tangent_y, -reach * tangent_x)
            >= 0.75
        )
        selected = strong & support
        detected |= selected
        strength = np.maximum(strength, np.where(selected, gain, 0))

    labels, n = ndi.label(detected, structure=np.ones((3, 3), bool))
    candidates = []
    count = 0
    for label in range(1, n + 1):
        y, x = np.nonzero(labels == label)
        if len(x) < minimum:
            continue
        count += len(x)
        candidates.append(
            {
                "x": round(float(x.mean()), 2),
                "y": round(float(y.mean()), 2),
                "pixels": int(len(x)),
                "gain": round(float(strength[y, x].max()), 2),
            }
        )
    candidates.sort(key=lambda c: (-c["pixels"], -c["gain"], c["y"], c["x"]))
    return {"count": int(count), "pixels": pixels, "candidates": candidates[:20]}


def sleeve_detail(control, bent, valid, moved):
    """Correlate fine luminance detail on the transported sleeve interior.

    Gate only on the reference texture and geometry, so a blurred render
    cannot remove its own difficult cases from the comparison.
    """
    keep = ndi.binary_erosion(valid, structure=np.ones((7, 7), bool)) & moved
    if keep.sum() < 24:
        return None

    def detail(image):
        y = image[..., :3].astype(float) @ np.array([0.2126, 0.7152, 0.0722])
        return (
            ndi.gaussian_filter(y, 0.65, radius=3)
            - ndi.gaussian_filter(y, 1.35, radius=3)
        )[keep]

    a, b = detail(control), detail(bent)
    if a.std() < 0.4:
        return None
    if b.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])

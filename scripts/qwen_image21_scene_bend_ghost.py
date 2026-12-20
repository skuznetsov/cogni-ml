"""Measure residual source-hand evidence against local background estimates.

These are image-space proposals. The surrounding image is an imperfect
background proxy and cannot establish what was behind the original hand.
"""

import numpy as np
from scipy import ndimage as ndi

from qwen_image21_scene_bend_depth import GRID, norm


def _remnants(a, b, field, mask, rig):
    delta = GRID - rig["palm"]
    axis = np.subtract(rig["palm"], rig["elbow"])
    # Source-connected dark fragments far from the destination arm.
    zone = (norm(delta) < 28) & (delta @ axis >= -0.6 * norm(axis) ** 2)
    dark = (a < 90) & zone
    hand = ndi.binary_propagation(
        dark & (norm(delta) < 7), structure=np.ones((3, 3)), mask=dark
    )
    x, y = np.rint(field).astype(int).transpose(2, 0, 1)
    new = (norm(field - GRID) > 1) & ((a[y, x] < 100) | mask[y, x])
    eligible = hand & ~ndi.binary_dilation(new, iterations=3)
    frag = eligible & (b < 90)
    labels, n = ndi.label(frag, structure=np.ones((3, 3)))
    return dict(
        wide_dark=int(frag.sum()),
        wide_largest=int(np.bincount(labels.ravel())[1:].max(initial=0)),
        wide_eligible=int(eligible.sum()),
    )


def _distal(rest, bent, rig, degrees, field, mask, a, b):
    """Inspect peripheral tips, including source pixels left at identity."""
    result = dict(
        distal_pixels=0,
        distal_stationary=0,
        distal_dark_pixels=0,
        distal_retained_pixels=0,
        distal_dark_retention=None,
        distal_detail_reference=None,
        distal_detail_retention=None,
        distal_blur_retention=None,
        distal_bright_smear=None,
        distal_dark_smear=None,
        distal_rgb_smear=None,
    )
    if not degrees:
        return result
    direction = np.subtract(rig["palm"], rig["elbow"]).astype(float)
    length = norm(direction)
    if length == 0:
        raise ValueError("elbow and palm must differ")
    direction /= length
    delta = GRID - rig["palm"]
    along = delta @ direction
    across = delta @ np.array([-direction[1], direction[0]])
    x, y = np.rint(field).astype(int).transpose(2, 0, 1)
    moving = norm(field - GRID) >= 3
    new_hand = mask[y, x] & moving
    # The old tip can lie outside the original palm disk and can remain
    # stationary in the inverse field. Exclude only transported foreground.
    zone = (
        (along >= -2)
        & (along <= 16)
        & (np.abs(across) <= 12)
        & (norm(delta) > 9)
        & ~ndi.binary_dilation(new_hand, iterations=3)
    )
    # The estimated silhouette can omit narrow fingertip pixels. Search a
    # wider band and estimate its surroundings independently of those pixels.
    band = ndi.binary_dilation(mask, iterations=6)
    surround = ~ndi.binary_dilation(mask, iterations=8)
    mass = ndi.gaussian_filter(surround.astype(float), 10)
    bg = ndi.gaussian_filter(a * surround, 10) / np.maximum(mass, 1e-9)
    tip = zone & band & (mass >= 0.03)
    result["distal_pixels"] = int(tip.sum())
    dark = np.maximum(bg - a, 0)
    strong = tip & (dark >= 8)
    result["distal_stationary"] = int((strong & ~moving).sum())
    result["distal_dark_pixels"] = int(strong.sum())
    if strong.any():
        ref = dark[strong]
        observed = np.maximum(bg - b, 0)[strong]
        result["distal_dark_retention"] = float(ref @ observed / (ref @ ref))
        result["distal_retained_pixels"] = int((observed >= 0.65 * ref).sum())
    # Include a visible ring outside the old silhouette to catch both bright
    # and dark halos. Changes here are only candidates for smearing.
    ring = zone & ~band
    if ring.any():
        change = b[ring] - a[ring]
        result["distal_bright_smear"] = float(np.maximum(change - 8, 0).mean())
        result["distal_dark_smear"] = float(np.maximum(-change - 8, 0).mean())
        result["distal_rgb_smear"] = float(
            np.abs(bent[ring][:, :3].astype(float) - rest[ring][:, :3]).mean()
        )
    interior = tip & ~ndi.binary_dilation(new_hand, iterations=5)
    if interior.sum() >= 8:

        def detail(image):
            return ndi.gaussian_filter(image, 0.65) - ndi.gaussian_filter(image, 1.5)

        ref = detail(a)[interior]
        energy = float(ref @ ref)
        if energy >= interior.sum() * 0.5**2:
            result["distal_detail_reference"] = float(np.sqrt(energy / interior.sum()))
            result["distal_detail_retention"] = float(
                ref @ detail(b)[interior] / energy
            )
            result["distal_blur_retention"] = float(
                ref @ detail(ndi.gaussian_filter(a, 2))[interior] / energy
            )
    return result


def ghost(rest, bent, rig, degrees, field, mask):
    """Measure vacated source-hand pixels away from transported foreground.

    Retention values are projections onto reference contrast or detail, with
    1 indicating an identical reference signal. They can exceed 1 or be
    negative. Blur retention is the detail projection of a sigma-2 blurred
    reference. Smear and excess values are mean positive luminance decreases
    beyond 8 levels, in the surrounding ring and valid source area respectively.
    Missing support or insufficient detail produces None. Degrees is retained
    for the shared bend diagnostic interface.
    """
    rest, bent = np.asarray(rest), np.asarray(bent)
    field, mask = np.asarray(field), np.asarray(mask, dtype=bool)
    if (
        rest.shape not in ((192, 192, 3), (192, 192, 4))
        or bent.shape != rest.shape
        or field.shape != (192, 192, 2)
        or mask.shape != (192, 192)
    ):
        raise ValueError("expected matching 192-pixel images, field and mask")
    if not np.isfinite(field).all() or (field < 0).any() or (field > 191).any():
        raise ValueError("invalid inverse field")
    if not np.isfinite(rest).all() or not np.isfinite(bent).all():
        raise ValueError("invalid image")
    x, y = np.rint(field).astype(int).transpose(2, 0, 1)
    transported = mask[y, x]
    # Exclude even nearby transported foreground to avoid counting the new arm.
    clear = ~ndi.binary_dilation(transported, iterations=3)
    hand = mask & (norm(GRID - rig["palm"]) <= 9)
    valid = hand & clear & (norm(field - GRID) >= 3)
    result = dict(
        pixels=int(valid.sum()),
        dark_pixels=0,
        reference_dark=None,
        dark_retention=None,
        detail_reference=None,
        detail_retention=None,
        blur_retention=None,
        smear_dark=None,
        dark_excess=None,
    )
    weights = np.array([0.2126, 0.7152, 0.0722])
    a = rest[..., :3].astype(float) @ weights
    b = bent[..., :3].astype(float) @ weights
    # Estimate a smooth local background using only visible surroundings in
    # the original. The same estimate is used for both images.
    surround = ~ndi.binary_dilation(mask, iterations=2)
    mass = ndi.gaussian_filter(surround.astype(float), 8)
    bg = ndi.gaussian_filter(a * surround, 8) / np.maximum(mass, 1e-9)
    result.update(_distal(rest, bent, rig, degrees, field, mask, a, b))
    result.update(
        _remnants(a, b, field, mask, rig)
        if degrees
        else dict(wide_dark=0, wide_largest=0, wide_eligible=0)
    )
    if not valid.any():
        return result
    valid &= mass >= 0.03
    if not valid.any():
        result["pixels"] = 0
        return result
    result["pixels"] = int(valid.sum())
    dark = np.maximum(bg - a, 0)
    strong = valid & (dark >= 8)
    result["dark_pixels"] = int(strong.sum())
    if strong.any():
        template = dark[strong]
        result["reference_dark"] = float(template.mean())
        observed = np.maximum(bg - b, 0)
        result["dark_retention"] = float(
            template @ observed[strong] / (template @ template)
        )
    # Look for dark smears in the visible ring around the old hand too.
    # Exclude the transported arm and original silhouette from this proxy.
    ring = (
        ndi.binary_dilation(hand, iterations=5)
        & ~ndi.binary_dilation(mask, iterations=1)
        & clear
    )
    if ring.any():
        result["smear_dark"] = float(np.maximum(a[ring] - b[ring] - 8, 0).mean())
    result["dark_excess"] = float(np.maximum(a[valid] - b[valid] - 8, 0).mean())

    def detail(image):
        return ndi.gaussian_filter(image, 0.65) - ndi.gaussian_filter(image, 1.5)

    # Avoid foreground edges in the detail filter footprint as well.
    interior = valid & ~ndi.binary_dilation(transported, iterations=5)
    if interior.sum() >= 8:
        ref = detail(a)[interior]
        energy = float(ref @ ref)
        if energy >= interior.sum() * 0.5**2:
            result["detail_reference"] = float(np.sqrt(energy / interior.sum()))
            result["detail_retention"] = float(ref @ detail(b)[interior] / energy)
            blurred = ndi.gaussian_filter(a, 2)
            result["blur_retention"] = float(ref @ detail(blurred)[interior] / energy)
    return result
